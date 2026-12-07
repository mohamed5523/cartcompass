# CartCompass customer segments

RFM and k-means customer segmentation of the UCI Online Retail transactions, validated with silhouette, stability
(ARI), a second clustering method, Isolation Forest and a time-based migration check, and turned into named segments
with one marketing action each. The segments are exploratory: they describe past buying behaviour only.

- Report for the marketing team: [segment_report.md](segment_report.md)
- Every data and modelling decision: [decision_log.md](decision_log.md)
- AI-drafted descriptions and their check: [ai_verification_log.md](ai_verification_log.md)

## Problem

An online gift retailer sends the same email to every customer. The marketing team needs a small number of segments
it can recognise by behaviour, each with a different action, and needs to know how far the segments can be trusted.
At most 5 campaigns can run per quarter; this is a project assumption, not a fact from the data.

## Data

- **Source:** [UCI Machine Learning Repository: Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail).
  Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33
- **Licence:** CC BY 4.0 (Creative Commons Attribution 4.0 International).
- **File:** `Online Retail.xlsx` (541,909 rows, 1 December 2010 to 9 December 2011), taken from the AMIT Topic 12
  course dataset pack, which holds the file as published on UCI. SHA-256:
  `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d`.
- **Where it goes:** download it from the UCI page and put it, unchanged, at `data/raw/Online Retail.xlsx`. The raw
  file is not part of the repository. On the first run the script saves a CSV copy at `data/online_retail.csv` so later
  runs are faster; delete it to read the Excel file again.

### Reading of each column

| Column | What one value means | Notes from the audit |
|---|---|---|
| InvoiceNo | Invoice number; one invoice is one order (visit) | 6 digits; a leading `C` marks a cancellation (9,288 rows); `A563185` to `A563187` are 3 "Adjust bad debt" rows with no customer |
| StockCode | Product code | Also service codes such as POST (postage), M (manual), D (discount) and BANK CHARGES |
| Description | Product name | 1,454 missing; not used |
| Quantity | Units on the line | Negative on cancellation lines |
| InvoiceDate | Date and time of the invoice | Used for recency and for the snapshot dates |
| UnitPrice | Price per unit in GBP | 2,517 rows at zero or below, almost all without a customer ID |
| CustomerID | 5-digit customer number | Missing on 135,080 rows (about a quarter); those rows cannot be segmented |
| Country | Customer's country | 38 countries, mostly the United Kingdom; not used for clustering |

One row is one product line of one invoice, so a customer's frequency is the number of distinct invoices, not the
number of rows.

## Setup

Python 3.13 was used. From the project folder:

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS and Linux
python -m pip install -r requirements.txt
```

`openpyxl` is needed to read the `.xlsx` file. The script prints the versions it runs with; the tested versions are
Python 3.13.18, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.9.1, SciPy 1.18.1 and Matplotlib 3.11.2 (all pinned in
`requirements.txt`).

## Run

```
python segmentation.py
```

The one script runs from the raw file to every output: tables in `outputs/`, figures in `figures/`, and
`decision_log.md`, `segment_report.md` and `ai_verification_log.md` in the project folder. It creates the output folders
if they are missing, and every run gives the same numbers.

Run time on Linux (Intel Xeon @ 2.30 GHz, 2 cores, 7 GB RAM): about 30 seconds the first time (reading the Excel file)
and about 10 seconds after that (reading the CSV copy).

### Configuration

All values that steer the analysis sit at the top of `segmentation.py`:

| Setting | Value | Use |
|---|---|---|
| `SEED` | 42 | k-means, subsamples, the Ward sample and Isolation Forest |
| `K_RANGE` | 3 to 8 | k values compared |
| `FINAL_K` | 4 | the chosen number of segments (reasons in the report) |
| `MAX_CAMPAIGNS` | 5 | campaign limit used in the choice of k |
| `MIN_SEGMENT_SHARE`, `MIN_MEAN_ARI` | 5%, 0.85 | conditions the chosen k must meet (checked in code) |
| `N_INIT` | 10 | k-means starts |
| `STABILITY_SEEDS` | 1 to 5 | seeds for the seed-stability ARI |
| `N_SUBSAMPLES`, `SUBSAMPLE_FRAC` | 20, 80% | subsample-stability ARI |
| `HIER_SAMPLE_SIZE` | 2,000 | random sample for Ward hierarchical clustering |
| `ISO_CONTAMINATION`, `ISO_TOP_N`, `ISO_N_ESTIMATORS` | 1%, 10, 200 | Isolation Forest share flagged, how many are listed in the report, number of trees |
| `LARGE_BUYER_INVOICES`, `LARGE_BUYER_SPEND` | 20, GBP 10,000 | how a flagged customer is described as a large buyer |
| `TOP_SPENDERS_CHECKED`, `DENDROGRAM_LEAVES` | 20, 30 | extreme customers compared between k-means and Ward; leaves shown in the dendrogram |
| `RECENCY_WORDS`, `FREQ_WORDS`, `SPEND_WORDS` | ratio limits | words used to name a segment from its ratios to the overall median |
| `MIGRATION_MONTHS_BACK` | 6 | earlier snapshot for the migration check |

The snapshot date is not a setting: it is taken from the data (the last invoice date plus one day, 2011-12-10).

## Folder structure

```
cartcompass/
├── data/raw/Online Retail.xlsx      # raw file, not committed
├── segmentation.py                  # the whole analysis
├── ai/prompt.md, ai/draft.md        # what was sent to the AI assistant and what came back
├── outputs/                         # CSV tables
├── figures/                         # PNG figures used in the report
├── decision_log.md
├── segment_report.md
├── ai_verification_log.md
├── requirements.txt
└── README.md
```

## Outputs

| File | Content |
|---|---|
| `outputs/rfm_features.csv` | One row per customer: recency (days), frequency (invoices), monetary (net spend, GBP) |
| `outputs/customer_segments.csv` | RFM plus segment number, segment name, `is_unusual` (Isolation Forest flag) and silhouette value |
| `outputs/segment_profiles.csv` | Per segment: customers, share, medians in original units, ratios to the overall median, name, action, mean silhouette and negative-silhouette share |
| `outputs/k_selection.csv` | Inertia, mean silhouette, seed and subsample ARI, smallest segment share for k = 3 to 8 |
| `outputs/method_comparison.csv` | k-means and Ward cluster sizes and median spend on the 2,000-customer sample |
| `outputs/unusual_customers.csv` | All customers flagged by Isolation Forest, most unusual first, with gross purchases, cancelled value and review group |
| `outputs/migration_table.csv` | Segment at the earlier snapshot against segment at the final snapshot |
| `outputs/cleaning_counts.csv` | Rows removed by each cleaning rule |
| `outputs/hand_check.csv` | RFM of three customers recomputed directly from their invoice lines |
| `outputs/ai_claim_checks.csv` | Every AI-drafted sentence with the column, the number and the verdict |
| `figures/rfm_before_after.png` | RFM distributions before and after log1p and scaling |
| `figures/elbow.png`, `figures/silhouette.png` | Inertia and mean silhouette for k = 3 to 8 |
| `figures/dendrogram_sample.png` | Ward dendrogram on the sample |
| `figures/pca_segments.png` | Segments in PCA 2D, with the flagged customers circled |
| `figures/segment_shares.png` | Share of customers per segment |

## Results in short

Four segments of the 4,317 identified customers: recent, very frequent, top-spend customers (16.7%); average-recency
repeat customers with above-average spend (27.1%); recent, occasional, low-spend customers (20.7%); and lapsed, mostly one-time,
low-spend customers (35.5%). Each has its own action and caveat in the action table of the report. Mean silhouette is
0.333, the seed ARI is 0.979 on average and the subsample ARI 0.906 on average.

![Segments in PCA 2D](figures/pca_segments.png)

An AI assistant was used only to draft the wording of the segment descriptions, from aggregated numbers; every sentence
was checked, and the removed ones are listed in `ai_verification_log.md`.
