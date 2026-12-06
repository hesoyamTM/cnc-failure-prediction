import argparse
import json
import warnings
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any

from sklearn.exceptions import ConvergenceWarning

from benchs.forecast.candidates import MODELS
from benchs.forecast.dataset import labelled_rows, labels, load_history
from benchs.forecast.evaluation import cross_validate, development, holdout, predict, score
from benchs.forecast.features import FEATURE_SETS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../data"))
    parser.add_argument("--out", type=Path, default=Path("../.local/forecast/grid.json"))
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    parser.add_argument("--features", nargs="*", default=list(FEATURE_SETS))
    args = parser.parse_args()
    warnings.simplefilter("ignore", ConvergenceWarning)
    rows = labelled_rows(load_history(args.data))
    dev, test = development(rows), holdout(rows)
    results = []
    for feature_set in args.features:
        names = FEATURE_SETS[feature_set]
        for model in args.models:
            per_fold, pooled = cross_validate(MODELS[model], names, dev)
            final = score(labels(test), predict(MODELS[model], names, dev, test))
            results.append(
                {
                    "model": model,
                    "features": feature_set,
                    "feature_count": len(names),
                    "cv_pr_auc_mean": fmean(s.pr_auc for s in per_fold),
                    "cv_pr_auc_min": min(s.pr_auc for s in per_fold),
                    "cv_folds": [asdict(s) for s in per_fold],
                    "cv_pooled": asdict(pooled),
                    "holdout": asdict(final),
                }
            )
            print(_line(results[-1]), flush=True)
    results.sort(key=lambda r: (-r["cv_pooled"]["pr_auc"], r["cv_pooled"]["brier"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"ran_at": datetime.now(UTC).isoformat(), "results": results}, indent=1)
    )
    print("\nTop 25 by pooled CV PR-AUC, then Brier")
    for result in results[:25]:
        print(_line(result))


def _line(result: dict[str, Any]) -> str:
    pooled, final = result["cv_pooled"], result["holdout"]
    return (
        f"{result['features']:<26}{result['model']:<24}"
        f"cv pr {pooled['pr_auc']:.4f} min {result['cv_pr_auc_min']:.4f} "
        f"brier {pooled['brier']:.4f} fa {pooled['false_alarms']:>3} miss {pooled['missed']:>3} | "
        f"holdout pr {final['pr_auc']:.4f} brier {final['brier']:.4f} "
        f"fa {final['false_alarms']:>2} miss {final['missed']:>2}"
    )


if __name__ == "__main__":
    main()
