"""Bounded input overlap, measurement and optional training helpers."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch

from mozaik.tokenizer.constants import BOS_ID, PAD_ID, SYSTEM_ID


def boundaries(ids, size, varlen):
    blocks = ids[:, ::size]
    starts = (blocks == BOS_ID) | (blocks == SYSTEM_ID)
    packed = bool(starts[:, 1:].any())
    if not (varlen and packed):
        return packed, None
    starts[:, 0] = True
    return packed, np.diff(np.append(np.flatnonzero(starts), starts.size)).tolist()


class Profile:
    """Optionally synchronize for timings. Default timers count wall time on the host."""

    def __init__(self, device, enabled):
        self.device = device
        self.sync = device.type == "cuda" and enabled
        self.times = {}

    def clock(self):
        if self.sync:
            torch.cuda.synchronize(self.device)
        return perf_counter()

    @contextmanager
    def phase(self, name):
        start = self.clock()
        yield
        self.times[name] = self.times.get(name, 0.0) + self.clock() - start

    def report(self, model, optimizer):
        import sys

        out = {"seconds": self.times, "synchronized": self.sync}
        self.times = {}
        if sys.platform != "win32":
            import resource

            out["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024
            )
        if self.device.type == "cuda":
            out["peak_vram_bytes"] = torch.cuda.max_memory_allocated(self.device)

        def size(ts):
            return sum(t.numel() * t.element_size() for t in ts if isinstance(t, torch.Tensor))

        out.update(
            parameter_bytes=size(model.parameters()),
            gradient_bytes=size(p.grad for p in model.parameters()),
            optimizer_bytes=size(v for state in optimizer.state.values() for v in state.values()),
        )
        return out


def batches_for_step(trainer, count):
    """Prefetch only within an update so checkpoints and schedule changes never run ahead."""
    cfg = trainer.cfg
    depth = min(count - 1, cfg.prefetch_batches)
    device = trainer.device
    transfer = trainer.transfer

    def fetch():
        ids, mask = next(trainer.batches)
        packed, segments = boundaries(ids, trainer.model.cfg.block_size, cfg.variable_attention)
        real = ids < 256
        counters = (
            ids.size,
            int(real.sum()),
            int((ids == PAD_ID).sum()),
            int((ids == SYSTEM_ID).sum()),
            int((real & mask).sum()) if mask is not None else int(real.sum()),
        )
        if transfer is None:
            tensors = trainer._to_tensors(ids, mask)
            event = None
        else:
            with torch.cuda.stream(transfer):
                tensors = trainer._to_tensors(ids, mask)
                event = transfer.record_event()
        return tensors, event, packed, segments, counters

    queue = deque()
    try:
        if depth:
            queue.extend(trainer.worker.submit(fetch) for _ in range(depth + 1))
        for i in range(count):
            with trainer.profile.phase("data_wait"):
                tensors, event, packed, segments, counters = (
                    queue.popleft().result() if depth else fetch()
                )
                if event is not None:
                    current = torch.cuda.current_stream(device)
                    current.wait_event(event)
                    for tensor in tensors:
                        if tensor is not None:
                            tensor.record_stream(current)
            yield *tensors, packed, segments, counters
            if depth and i + depth + 1 < count:
                queue.append(trainer.worker.submit(fetch))
    finally:
        for job in queue:
            job.cancel()


def start_inputs(trainer):
    trainer.worker = ThreadPoolExecutor(1) if trainer.cfg.prefetch_batches else None
    trainer.transfer = (
        torch.cuda.Stream(device=trainer.device)
        if trainer.worker and trainer.device.type == "cuda"
        else None
    )


@torch.no_grad()
def update_ema(ema, model, decay):
    if decay:
        torch._foreach_lerp_(list(ema.values()), [p for p in model.parameters()], 1 - decay)


@contextmanager
def ema_weights(ema, model):
    def swap():
        for name, p in model.named_parameters():
            p.data, ema[name] = ema[name], p.data

    if ema:
        swap()
    try:
        yield
    finally:
        if ema:
            swap()
