import io

from mozaik import progress


def test_plain_stream_refreshes_rarely(monkeypatch):
    monkeypatch.setattr(progress, "interactive", lambda: False)
    bar = progress.tqdm(total=10, file=io.StringIO())
    assert bar.mininterval == progress.PLAIN_STREAM_INTERVAL
    bar.close()


def test_terminal_keeps_tqdm_defaults(monkeypatch):
    monkeypatch.setattr(progress, "interactive", lambda: True)
    bar = progress.tqdm(total=10, file=io.StringIO())
    assert bar.mininterval < 1
    bar.close()


def test_plain_stream_output_has_few_lines(monkeypatch):
    monkeypatch.setattr(progress, "interactive", lambda: False)
    out = io.StringIO()
    for _ in progress.tqdm(range(100_000), file=out):
        pass
    assert out.getvalue().count("\r") + out.getvalue().count("\n") <= 3


def test_explicit_interval_wins(monkeypatch):
    monkeypatch.setattr(progress, "interactive", lambda: False)
    bar = progress.tqdm(total=1, mininterval=1.0, file=io.StringIO())
    assert bar.mininterval == 1.0
    bar.close()
