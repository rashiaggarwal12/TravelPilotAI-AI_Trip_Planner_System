"""Write the held-out labeling sheet: 100 stops sampled from the labeled
plans, shown WITHOUT the existing labels, for a person to label blind.

    python -m eval.make_heldout_sheet

Fill the `outdoor` column with y or n and leave the rest unchanged. Once
filled, eval.monitoring_eval reports (1) agreement between your labels and
the original ones and (2) the classifier scored on your labels only. Those
100 stops are then the test set; keyword tuning may only look at the rest.
"""

import csv
import json
import random
from pathlib import Path

from eval.monitoring_eval import LABELS_PATH, load_plans

SHEET_PATH = Path(__file__).resolve().parent / "data" / "heldout_labels.csv"
N_STOPS = 100
SEED = 20261206


def main():
    if SHEET_PATH.exists():
        raise SystemExit(f"{SHEET_PATH} already exists; delete it first to resample.")

    plans = load_plans()
    keys = sorted(json.loads(LABELS_PATH.read_text(encoding="utf-8"))["labels"])
    sample = sorted(random.Random(SEED).sample(keys, N_STOPS),
                    key=lambda k: tuple(int(x) for x in k.split(".")))

    with SHEET_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "destination", "category", "title", "location", "outdoor"])
        for key in sample:
            pid, day, idx = (int(x) for x in key.split("."))
            plan = plans[pid]
            stop = next(d for d in plan.itinerary if d.day == day).stops[idx]
            writer.writerow([key, plan.trip_summary.destination, stop.category, stop.title, stop.location, ""])
    print(f"Wrote {N_STOPS} stops to {SHEET_PATH}")


if __name__ == "__main__":
    main()
