# Product Quality Watchlist

**Which ten products should a retail product-operations manager investigate this month?** Review volume makes manual triage difficult. This project compares a predictive queue with strong historical ranking rules and turns review history into a small, evidence-backed investigation queue. It measures prioritization of future low ratings, not verified defects.

## Main result: keep the historical ranking

In the eight complete months January–August 2023, the model captured **251 future one- and two-star reviews versus 242 for the validation-selected historical rule**, across the same 80 product review slots (**+3.72%**, paired month-bootstrap 95% interval −12.41% to +23.93%). The predeclared improvement target was +10%, so the model did not qualify for replacement. The rule uses a smoothed recent negative-review rate times a recent volume estimate.

| Approach | 2022 validation: low ratings captured (120 slots) | 2023 holdout: low ratings captured (80 slots) |
|---|---:|---:|
| Recent negative count | 649 | 248 |
| Smoothed rate × volume (chosen baseline) | 719 | 242 |
| Recent negative trend | 719 | 256 |
| Recent volume | 608 | 260 |
| Poisson gradient boosting | 719 | 251 |

The tie between the smoothed rate and trend rules was resolved alphabetically on validation, before the test. Volume alone captured 260 in the holdout; this is a diagnostic comparison, not a new baseline selected after seeing test outcomes. The predictive layer did not demonstrate meaningful incremental value. Retain the frozen historical rule pending another ready-to-deploy validation period. See [saved metrics](results/metrics.json).

### Coverage matters

The holdout contains 3,358 observed low ratings overall, of which 1,084 were for historically eligible products. The queue can only cover that eligible subset. Another 626 negatives were for products first observed in the target month; the history-only system cannot rank them in advance. Other ineligible products lack enough recent reviews. Review counts decline sharply from January (868 negatives) to August (59); the source does not establish whether this is demand or incomplete collection. A missing review is not a successful product outcome.

## Try the manager's evidence workflow (no dataset download)

Python 3.12; the saved case demo uses only the standard library.

```sh
python review.py
python review.py CASE-01
```

The ten anonymized aggregate cases come from the January 2023 historical-rule queue. They expose past-month review and negative counts, verified-purchase counts, the experimental model's next-month forecast and selected keyword themes. No current-month outcome or product ID appears in this public demo. Theme counts are overlapping literal dictionary matches among past low-rating reviews, not independently validated complaint categories; rare matches (fewer than three) are hidden. A manager checks the actual product evidence locally before deciding to investigate quality, investigate the listing, monitor, or request more evidence.

### Where AI could add value

The experimental model predicts next-month low-rating review counts. This is not the same as a defect probability. A separate, optional local language model selects which available evidence IDs to bring to a human review and suggests an allowed investigation action. It receives only closed-dictionary aggregate counts, no review text, product identifier or reviewer ID. Its answer must have exactly an allowed action and verified evidence IDs including the total review and negative-review counts. Free-form claims are rejected. Failure to connect or verify returns the same manual evidence without pretending an agent ran.

With a local Ollama server and a model already installed:

```sh
python review.py CASE-01 --agent qwen2.5:3b
```

Local inference uses a loopback-only HTTP connection, ignores environment proxies and rejects redirects. Responses larger than 1 MiB are rejected and the manual evidence card remains available.

The human review-speed outcome has **not been measured**; the tool is not a claim of AI benefit. A future counterbalanced review trial should compare the same queues and same aggregate facts, with/without optional agent suggestions, against independently adjudicated evidence relevance and investigation decisions. Require at least 20% faster median review at no loss of decision or evidence accuracy. Include failures, ambiguous themes, and time to correct a mistaken suggestion in both arms. No customer contact or product changes occur.

## Reproduce with the real historical data

Publisher: [McAuley Lab Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), All_Beauty review records. The official file is [All_Beauty.jsonl.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz). Downloaded source gzip SHA-256: `ee00e66835567c3f12fde6a482f8d7055c22cac2d0924f677263affdd8a0e349`. 701,528 accepted records across 112,565 parent product identifiers; 0 invalid rows. First timestamp is November 2000; latest is 9 September 2023 UTC, so September is excluded. No raw reviews or reviewer identifiers are stored in the repository. Product ID and review text exist only in the local input; text is reduced to fixed keyword counts in memory and discarded.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p .local
curl -fL https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz -o .local/beauty.jsonl.gz
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python watchlist.py .local/beauty.jsonl.gz --out .local/replay
python -m unittest -v
```

To inspect an actual local queue, generate it for a historical decision month using the validated rule. It includes only the product identifier and aggregate past evidence, no individual reviews. Keep the output local.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python generate_queue.py .local/beauty.jsonl.gz 2023-01 > .local/queue.json
python review.py CASE-01 --cases .local/queue.json
```

The experimental model can be requested for comparison with `--policy model`; it is not the recommended policy. The local generator fits on the same frozen history. Do not use the 2023 snapshot as if it were current; later product reviews are unobserved.

## Frozen temporal protocol

- Unit: parent product × calendar month (UTC). Outcome: number of observed reviews with rating ≤2 in the target month. Reviews with ratings 1–5 only. No product title, reviewer demographics, price, sales, or text embedding inputs. Review records are counted as supplied, not verified unique customers or independent product experiences.
- Eligible: at least five reviews in the three prior complete calendar months and at least one in the last month. Every method gets the same ten slots (or fewer when fewer eligible products), with stable product identifier tie-break. Absence of an eligible product's next-month review in this file counts as zero *observed* low ratings.
- Train one fixed Poisson histogram-gradient-boosting regressor on eligible month/product rows January 2012–December 2021 (65,344 rows). Features: prior 1/3/6/12 calendar-month review, negative and verified-purchase totals; smoothed rates; recent volume trend; month; prior 3-month low-rating theme counts. All features are strictly before target month. Include zero-count outcomes. Fixed hyperparameters: 120 iterations, 15 leaf nodes, 50 samples minimum per leaf, L2 4, seed 17. No model retuning or refit on the 2023 outcome data.
- Compare against fixed simple rules: recent three-month negative mean; smoothed negative rate (negative+1)/(reviews+5) times average of latest-month and three-month-average volume; trend-weighted negative count (60% latest month, 40% three-month average); and average recent volume. Choose historical comparator on all 2022 months by captured low ratings, alphabetical ties. Freeze prior to Jan–Aug 2023; 5,000 paired month bootstrap replicates quantify uncertainty conditional on the historical months. Target ≥10% improvement over the validation-selected baseline.
- The review component uses a fixed lexicon for packaging, damage/leaks, irritation, mismatch and performance. It does not validate the underlying event or identify an individual; keyword matching is noisy and may pick up negation. Public preview omits raw text, product identifiers and rare theme counts.

The analysis is a historical review-prioritization benchmark from one selected Amazon category. Low-star reviews are a proxy for customer feedback, not independently established defects, product safety signals, sales, refunds, or prevented losses. No real operational outcome or causal improvement is measured.
