# CartCompass customer segments

RFM and k-means customer segmentation of the UCI Online Retail transactions, validated with silhouette, stability
(ARI), a second clustering method, Isolation Forest and a time-based migration check, and turned into named segments
with one marketing action each. The segments are exploratory: they describe past buying behaviour only.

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
