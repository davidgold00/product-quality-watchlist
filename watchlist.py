"""Retrospective monthly queue replay using public anonymized product reviews."""
import argparse
import gzip
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz"
THEMES = {
    "packaging": r"\b(packag\w*|seal\w*|bottle|pump|cap)\b",
    "damage_leak": r"\b(leak\w*|broken|damage\w*|spill\w*)\b",
    "irritation": r"\b(rash|irritat\w*|itch\w*|burn\w*|allerg\w*)\b",
    "mismatch": r"\b(wrong|counterfeit|fake|not as described|different from)\b",
    "performance": r"\b(does not work|did not work|doesn't work|didn't work|ineffectiv\w*|no results|disappoint\w*)\b",
}
PATTERNS = {k: re.compile(v, re.I) for k, v in THEMES.items()}
COUNTS = ["n", "negative", "verified", *THEMES]
FEATURES = [f"{k}{w}" for w in (1, 3, 6, 12) for k in ("n", "negative", "verified")] + [
    "rate3", "rate6", "trend", "month",
    *[f"{k}3" for k in THEMES],
]
BASELINES = ["recent_negative", "smoothed_rate_volume", "trend", "recent_volume"]
TARGET = .10
SLOTS = 10
TRAIN_START = pd.Period("2012-01", freq="M")
VALID_START = pd.Period("2022-01", freq="M")
TEST_START = pd.Period("2023-01", freq="M")
TEST_END = pd.Period("2023-09", freq="M")  # September excluded conservatively.


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def aggregate(path):
    """Never retain raw text or reviewer identity. Only closed dictionary counts."""
    cells = defaultdict(lambda: [0] * len(COUNTS))
    total = invalid = 0
    earliest = latest = None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            total += 1
            obj = json.loads(line)
            try:
                asin = obj["parent_asin"]
                ts = int(obj["timestamp"])
                rating = float(obj["rating"])
                if not isinstance(asin, str) or not asin or not 1 <= rating <= 5:
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                invalid += 1
                continue
            earliest = ts if earliest is None else min(earliest, ts)
            latest = ts if latest is None else max(latest, ts)
            # UTC month assignment; no timestamps or reviewer IDs retained.
            from datetime import datetime, timezone
            dt = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
            month = dt.year * 12 + dt.month - 1
            row = cells[(asin, month)]
            row[0] += 1
            negative = rating <= 2
            row[1] += negative
            row[2] += obj.get("verified_purchase") is True
            if negative:
                text = str(obj.get("title") or "") + " " + str(obj.get("text") or "")
                for i, pattern in enumerate(PATTERNS.values(), start=3):
                    row[i] += bool(pattern.search(text))
    data = pd.DataFrame([(p, m, *v) for (p, m), v in cells.items()],
                        columns=["product", "month_id", *COUNTS])
    return data, {"source_sha256": digest(path), "input_records": total,
                  "invalid_records": invalid, "products": int(data["product"].nunique()),
                  "first_utc": str(pd.to_datetime(earliest, unit="ms", utc=True)),
                  "last_utc": str(pd.to_datetime(latest, unit="ms", utc=True))}


def mid(month):
    return month.year * 12 + month.month - 1


def make_month(data, month, labels=True):
    """Only prior complete months determine eligibility and features."""
    cut = mid(month)
    hist = data[(data.month_id < cut) & (data.month_id >= cut - 12)]
    sums = {}
    for w in (1, 3, 6, 12):
        names = COUNTS if w == 3 else ["n", "negative", "verified"]
        sums[w] = hist[hist.month_id >= cut - w].groupby("product")[names].sum().add_suffix(str(w))
    d = sums[3].join([sums[1], sums[6], sums[12]], how="left").fillna(0)
    d = d[(d.n3 >= 5) & (d.n1 >= 1)].copy()
    d["rate3"] = (d.negative3 + 1) / (d.n3 + 5)
    d["rate6"] = (d.negative6 + 1) / (d.n6 + 5)
    d["trend"] = (d.n1 - (d.n3 - d.n1) / 2)
    d["month"] = month.month
    d["period"] = str(month)
    d["recent_negative"] = d.negative3 / 3
    d["smoothed_rate_volume"] = d.rate3 * (d.n1 + d.n3 / 3) / 2
    d["trend_score"] = (d.negative1 * .6 + d.negative3 / 3 * .4)
    # Preserve the separate feature name; baseline keys are explicit below.
    d["recent_volume"] = (d.n1 + d.n3 / 3) / 2
    d["product"] = d.index
    if labels:
        current = data[data.month_id == cut].set_index("product")
        d["y"] = current.negative.reindex(d.index).fillna(0).astype(int)
        eligible_negative = int(d.y.sum())
        total_negative = int(current.negative.sum())
        previously_seen = set(data.loc[data.month_id < cut, "product"])
        first_seen = int(current.loc[~current.index.isin(previously_seen), "negative"].sum())
        return d.reset_index(drop=True), {"all_negative": total_negative,
            "eligible_negative": eligible_negative, "first_seen_negative": first_seen}
    return d.reset_index(drop=True)


def rank(frame, key):
    col = "trend_score" if key == "trend" else key
    return frame.sort_values([col, "product"], ascending=[False, True], kind="stable").head(SLOTS)


def monthly_result(d, counts):
    row = {"month": d.period.iloc[0], "eligible_products": len(d),
           "slots": min(SLOTS, len(d)), **counts}
    for key in (*BASELINES, "model"):
        row[key] = int(rank(d, key).y.sum())
    return row


def fit(train):
    # One prespecified model; Poisson loss estimates expected counts, not defect probability.
    return HistGradientBoostingRegressor(loss="poisson", max_iter=120, max_leaf_nodes=15,
            min_samples_leaf=50, l2_regularization=4, random_state=17).fit(train[FEATURES], train.y)


def evaluate(data):
    partitions = []
    # Train labels through Dec 2021 only. Eligibility and features precede each target month.
    for month in pd.period_range(TRAIN_START, VALID_START - 1, freq="M"):
        d, _ = make_month(data, month)
        if len(d):
            partitions.append(d)
    train = pd.concat(partitions, ignore_index=True)
    model = fit(train)
    validation = []
    for month in pd.period_range(VALID_START, TEST_START - 1, freq="M"):
        d, c = make_month(data, month)
        d["model"] = model.predict(d[FEATURES])
        validation.append(monthly_result(d, c))
    chosen = min(BASELINES, key=lambda k: (-sum(x[k] for x in validation), k))
    return model, validation, chosen, len(train)


def holdout(data, model, chosen):
    rows, frames = [], []
    for month in pd.period_range(TEST_START, TEST_END - 1, freq="M"):
        d, c = make_month(data, month)
        d["model"] = model.predict(d[FEATURES])
        rows.append(monthly_result(d, c))
        frames.append(d)
    a = np.array([r[chosen] for r in rows])
    b = np.array([r["model"] for r in rows])
    rng = np.random.default_rng(173)
    idx = rng.integers(0, len(rows), (5000, len(rows)))
    den = a[idx].sum(1)
    boot = (b[idx].sum(1)[den > 0] / den[den > 0]) - 1
    lift = float(b.sum() / a.sum() - 1)
    result = {"selected_baseline": chosen, "slots": sum(r["slots"] for r in rows),
              "baseline_negatives": int(a.sum()), "model_negatives": int(b.sum()),
              "relative_lift": lift, "month_bootstrap_95": np.quantile(boot,[.025,.975]).tolist(),
              "target_lift": TARGET, "meets_target": lift >= TARGET,
              "monthly": rows, "all_negative": sum(r["all_negative"] for r in rows),
              "eligible_negative": sum(r["eligible_negative"] for r in rows),
              "first_seen_negative": sum(r["first_seen_negative"] for r in rows),
              "all_baseline_counts": {k: sum(r[k] for r in rows) for k in BASELINES}}
    return result, frames


def evidence(row, case_id):
    """Safe aggregate selection; suppress rare dictionary matches, no product/text IDs."""
    return {"case_id": case_id, "period": row.period, "facts": {
        "reviews_last_month": int(row.n1), "reviews_last_3_months": int(row.n3),
        "negative_last_month": int(row.negative1), "negative_last_3_months": int(row.negative3),
        "verified_last_3_months": int(row.verified3), "predicted_next_month_negative": round(float(row.model), 5),
        "recent_negative_per_month": round(float(row.recent_negative), 5),
        **{f"theme_{k}": int(row[f"{k}3"]) for k in THEMES if row[f"{k}3"] >= 3}}}


def run(path):
    data, provenance = aggregate(path)
    model, dev, baseline, train_rows = evaluate(data)
    result, frames = holdout(data, model, baseline)
    selected = "model" if result["meets_target"] else baseline
    # A public aggregate walkthrough uses sequential case IDs, never product IDs.
    samples = [evidence(r, f"CASE-{i:02d}") for i, (_, r) in
               enumerate(rank(frames[0], selected).iterrows(), 1)]
    output = {"provenance": provenance, "train_product_months": train_rows,
              "baseline_validation": {k: sum(r[k] for r in dev) for k in (*BASELINES, "model")},
              "validation_monthly": dev, "holdout": result, "recommended_policy": selected}
    return output, samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    result, samples = run(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("metrics.json", result), ("review_cases.json", samples)):
        (args.out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
