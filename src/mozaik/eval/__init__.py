"""Evaluation: bits per byte (BPB), Turkish and English benchmarks, chat samples, speed."""

from mozaik.eval.bpb import bpb_from_sequences, bpb_from_sft, evaluate_bpb
from mozaik.eval.chat_eval import CHAT_QUESTIONS, run_chat_eval
from mozaik.eval.report import write_report
from mozaik.eval.speed import measure_speed
from mozaik.eval.tasks import TASKS, MCItem, evaluate_items, evaluate_tasks, score_choices

__all__ = [
    "CHAT_QUESTIONS",
    "TASKS",
    "MCItem",
    "bpb_from_sequences",
    "bpb_from_sft",
    "evaluate_bpb",
    "evaluate_items",
    "evaluate_tasks",
    "measure_speed",
    "run_chat_eval",
    "score_choices",
    "write_report",
]
