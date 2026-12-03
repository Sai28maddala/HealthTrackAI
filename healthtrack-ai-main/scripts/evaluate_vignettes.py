"""Print triage accuracy, under-/over-triage and a confusion matrix for tests/vignettes.json.

    python scripts/evaluate_vignettes.py
    python scripts/evaluate_vignettes.py --details     # also list every case
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from healthtrack.ml.training import ensure_model  # noqa: E402
from healthtrack.vignettes import DEFAULT_PATH, LEVELS, evaluate, load_vignettes, summarise  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--details", action="store_true", help="list every vignette and its result")
    args = parser.parse_args()

    outcomes = evaluate(load_vignettes(args.path), ensure_model())
    s = summarise(outcomes)
    if args.details:
        for o in outcomes:
            flag = "UNDER" if o.under else "over" if o.over else "ok"
            print(f"{o.vignette.id:<5}{flag:<6}expected {o.vignette.expected:<13}got {o.predicted:<13}{o.vignette.symptoms}")
        print()
    print(f"Vignettes: {s['total']}  (illustrative, not clinically validated)")
    print(f"Triage accuracy:     {s['accuracy']:.1%}")
    print(f"UNDER-triage rate:   {s['under_triage_rate']:.1%}   <- the safety metric; target is 0%")
    print(f"Over-triage rate:    {s['over_triage_rate']:.1%}")
    print(f"Emergency cases:     {s['emergency_cases']}, under-triaged: {s['emergency_under_triage_rate']:.1%}")
    print("\nConfusion matrix (rows = expected minimum, columns = predicted)")
    print(f"{'':<14}" + "".join(f"{p:>14}" for p in LEVELS))
    for e in LEVELS:
        print(f"{e:<14}" + "".join(f"{s['confusion_matrix'][e][p]:>14}" for p in LEVELS))
    if s["under_triaged"]:
        print("\nUNDER-TRIAGED:", ", ".join(s["under_triaged"]))
    return 1 if s["under_triaged"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
