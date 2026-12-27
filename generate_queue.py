"""Generate local product IDs and aggregate evidence for a historical target month."""
import argparse
import json
from pathlib import Path

import pandas as pd
from watchlist import FEATURES, TEST_START, aggregate, evaluate, make_month, rank, evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("month", type=lambda s: pd.Period(s, freq="M"))
    p.add_argument("--policy", choices=["validated_baseline", "model"], default="validated_baseline")
    args = p.parse_args()
    if args.month < TEST_START:
        p.error("Target month must follow the 2022 validation period.")
    data, provenance = aggregate(args.file)
    model, _, baseline, _ = evaluate(data)
    d = make_month(data, args.month, labels=False)
    if not len(d):
        p.error("No historically eligible products in the input; check data coverage.")
    d["model"] = model.predict(d[FEATURES])
    key = baseline if args.policy == "validated_baseline" else "model"
    out = []
    for i, (_, row) in enumerate(rank(d, key).iterrows(), 1):
        case = evidence(row, f"CASE-{i:02d}")
        case["local_product_id"] = row["product"]
        case["policy"] = key
        out.append(case)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
