"""Reproduces P01-D1 question classification benchmark with per-category P/R, macro F1, and confusion matrix."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pytest

from app.classification import QuestionCategory, QuestionClassifier

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DEV_PATH = FIXTURES_DIR / "question_benchmark_dev.json"
EVAL_PATH = FIXTURES_DIR / "question_benchmark_eval.json"
ALL_CATEGORIES: List[str] = [c.value for c in QuestionCategory]


def _evaluate_classification(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
    actionable = [ex for ex in examples if ex.get("is_actionable") and ex.get("expected_category")]
    confusion: Dict[str, Counter[str]] = {cat: Counter() for cat in ALL_CATEGORIES}

    for ex in actionable:
        gold = ex["expected_category"]
        pred = QuestionClassifier.classify(ex["text"]).category.value
        confusion[gold][pred] += 1

    per_category: Dict[str, Dict[str, float]] = {}
    f1_scores: List[float] = []
    for cat in ALL_CATEGORIES:
        tp = confusion[cat][cat]
        fp = sum(confusion[other][cat] for other in ALL_CATEGORIES if other != cat)
        fn = sum(confusion[cat][other] for other in ALL_CATEGORIES if other != cat)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_category[cat] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }
        if (tp + fn) > 0:
            f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return {
        "total_actionable": len(actionable),
        "per_category": per_category,
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": {cat: dict(confusion[cat]) for cat in ALL_CATEGORIES},
    }


@pytest.mark.parametrize("split,path", [("dev", DEV_PATH), ("eval", EVAL_PATH)])
def test_p01_d1_classification_metrics(split: str, path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = _evaluate_classification(payload["examples"])
    print(f"\n[{split}] macro_f1={metrics['macro_f1']} per_category={metrics['per_category']}")
    assert metrics["total_actionable"] > 0
    assert metrics["macro_f1"] >= 0.80
    assert set(metrics["per_category"].keys()) == set(ALL_CATEGORIES)
    assert set(metrics["confusion_matrix"].keys()) == set(ALL_CATEGORIES)
