# AI verification log

An AI assistant was used only to draft the wording of the segment descriptions. It received the aggregated table
below and nothing else: no customer rows and no customer IDs. Every sentence of its draft was turned into a check
against `outputs/segment_profiles.csv`; the checks run inside `segmentation.py` (section 11) and their results are also
saved in `outputs/ai_claim_checks.csv`.

Rule used: a sentence is SUPPORTED only if every number in it matches the table and its wording claims no more than
the table shows. A segment number without the word median is read as the typical (median) customer of that segment,
because the shared table holds only medians; a sentence that says something about every customer ("they bought once")
needs the share of customers it is true for. Reasons, customer types, channels, attitudes and predicted responses are
always REMOVED, because no column in the data measures them.

## 1. Aggregated input shared

Overall medians: recency 51.00, frequency 2.00, monetary 653.75.

| segment | name | customers | share_pct | median_recency | median_frequency | median_monetary | recency_vs_overall | frequency_vs_overall | monetary_vs_overall |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Recent, very frequent, top spend | 719 | 16.66 | 9.00 | 10.00 | 3,550.70 | 0.18 | 5.00 | 5.43 |
| 2 | Average recency, repeat, above-average spend | 1,172 | 27.15 | 52.00 | 4.00 | 1,329.11 | 1.02 | 2.00 | 2.03 |
| 3 | Recent, occasional, low spend | 892 | 20.66 | 20.00 | 2.00 | 401.80 | 0.39 | 1.00 | 0.61 |
| 4 | Lapsed, mostly one-time, low spend | 1,534 | 35.53 | 187.00 | 1.00 | 296.86 | 3.67 | 0.50 | 0.45 |

## 2. Prompt

You are helping a marketing analyst at an online gift retailer. The table below is an aggregated profile of four
customer segments: number of customers, share of customers, median recency (days since the last purchase), median
frequency (number of invoices), median monetary (net spend in GBP) and each median divided by the median of all
customers. It holds no customer rows and no customer IDs.

For each segment, write 4 to 5 short sentences that a marketing manager can read, one sentence per line. After each
sentence, say in brackets which column and which comparison it comes from. Use only the numbers in the table.

{aggregated table, as stored in ai_verification_log.md}

## 3. Draft received

## Segment 1: Recent, very frequent, top spend
These are your most valuable customers, with the highest median spend of the four segments. (median_monetary, highest of the four)
Their median customer last bought 9 days before the snapshot and placed 10 orders. (median_recency, median_frequency)
They spend £3,550.70, about 5.4 times the typical customer. (monetary_vs_overall 5.43)
They are highly loyal to the brand. (median_frequency 10)
They will respond well to exclusive previews of new ranges. (median_frequency and median_recency)

## Segment 2: Average recency, repeat, above-average spend
This is a steady group of 1,172 customers, 27.2% of the base. (customers, share_pct)
They place a median of 4 orders and spend £1,329.11, about twice the typical customer. (median_frequency, monetary_vs_overall 2.03)
Their last order was 52 days ago, close to the typical customer's 51 days. (median_recency, recency_vs_overall 1.02)
Most of them are small businesses that restock regularly. (median_frequency 4)
They are at risk of churning in the next quarter. (recency_vs_overall 1.02)

## Segment 3: Recent, occasional, low spend
These customers bought recently, a median of 20 days ago. (median_recency, recency_vs_overall 0.39)
They are new customers who have only just discovered the shop. (median_recency 20, median_frequency 2)
They have a median of 2 orders and £401.80 of spend, below the typical £653.75. (median_frequency, median_monetary, overall median)
Many of them found the shop through social media. (recent purchase with low frequency)
A small incentive will turn them into repeat buyers. (median_frequency 2)

## Segment 4: Lapsed, mostly one-time, low spend
This is the largest segment, with 35.5% of customers. (share_pct, largest of the four)
They bought once and spent £296.86. (median_frequency 1, median_monetary)
Their last order was 187 days ago, 3.7 times longer than the typical customer. (median_recency, recency_vs_overall 3.67)
They were probably disappointed with delivery times. (recency_vs_overall 3.67)
A discount should bring them back. (median_frequency 1)

## 4. Verification, sentence by sentence

| Segment | Sentence | AI stated source | Column checked | Number | Verdict | Reason |
|---|---|---|---|---|---|---|
| 1 | These are your most valuable customers, with the highest median spend of the four segments. | median_monetary, highest of the four | median_monetary | 3,550.70 vs next highest 1,329.11 | SUPPORTED |  |
| 1 | Their median customer last bought 9 days before the snapshot and placed 10 orders. | median_recency, median_frequency | median_recency, median_frequency | 9 days, 10 invoices | SUPPORTED |  |
| 1 | They spend £3,550.70, about 5.4 times the typical customer. | monetary_vs_overall 5.43 | median_monetary, monetary_vs_overall | median 3,550.70 (middle half 2,233.52 to 6,138.24), ratio 5.43 | SUPPORTED | Read as the typical (median) customer of the segment against the typical customer overall |
| 1 | They are highly loyal to the brand. | median_frequency 10 | median_frequency | 10 invoices | REMOVED | Repeat purchases are not a measure of loyalty or attitude; the data has no such column |
| 1 | They will respond well to exclusive previews of new ranges. | median_frequency and median_recency | median_frequency, median_recency | 10 invoices, 9 days | REMOVED | Past purchases do not show how anyone will respond to a campaign; there is no campaign data |
| 2 | This is a steady group of 1,172 customers, 27.2% of the base. | customers, share_pct | customers, share_pct | 1,172 customers, 27.1485% | REMOVED | The share is 27.1% to one decimal, not 27.2%, and no column measures "steady" |
| 2 | They place a median of 4 orders and spend £1,329.11, about twice the typical customer. | median_frequency, monetary_vs_overall 2.03 | median_frequency, median_monetary, monetary_vs_overall | 4 invoices, 1,329.11, ratio 2.03 | SUPPORTED |  |
| 2 | Their last order was 52 days ago, close to the typical customer's 51 days. | median_recency, recency_vs_overall 1.02 | median_recency, recency_vs_overall | median 52 vs 51 days, ratio 1.02 | SUPPORTED | Read as the typical customer of the segment against the typical customer |
| 2 | Most of them are small businesses that restock regularly. | median_frequency 4 | median_frequency | 4 invoices | REMOVED | The data has no customer type and no purchase-interval column |
| 2 | They are at risk of churning in the next quarter. | recency_vs_overall 1.02 | recency_vs_overall | 1.02 | REMOVED | A prediction about the future; recency equal to the typical customer does not show a risk |
| 3 | These customers bought recently, a median of 20 days ago. | median_recency, recency_vs_overall 0.39 | median_recency, recency_vs_overall | 20 days, ratio 0.39 | SUPPORTED |  |
| 3 | They are new customers who have only just discovered the shop. | median_recency 20, median_frequency 2 | median_frequency | 2 invoices | REMOVED | The table has no first-purchase date, and a median of 2 invoices means at least half have bought twice |
| 3 | They have a median of 2 orders and £401.80 of spend, below the typical £653.75. | median_frequency, median_monetary, overall median | median_frequency, median_monetary | 2 invoices, 401.80 vs 653.75 | SUPPORTED |  |
| 3 | Many of them found the shop through social media. | recent purchase with low frequency | median_recency, median_frequency | 20 days, 2 invoices | REMOVED | Recency and frequency say nothing about how customers found the shop; the data has no channel column |
| 3 | A small incentive will turn them into repeat buyers. | median_frequency 2 | median_frequency | 2 invoices | REMOVED | The median customer already has 2 invoices, and the effect of an incentive is a predicted result that only an A/B test can show |
| 4 | This is the largest segment, with 35.5% of customers. | share_pct, largest of the four | share_pct | 35.53%, next largest 27.15% | SUPPORTED |  |
| 4 | They bought once and spent £296.86. | median_frequency 1, median_monetary | median_frequency, median_monetary | median 1 invoice, but only 71.9% of the segment have exactly 1; median spend 296.86 | REMOVED | "They bought once" is said of everyone, and more than a quarter of the segment bought more than once |
| 4 | Their last order was 187 days ago, 3.7 times longer than the typical customer. | median_recency, recency_vs_overall 3.67 | median_recency, recency_vs_overall | median 187 days, ratio 3.67 | SUPPORTED | Read as the typical customer of the segment against the typical customer |
| 4 | They were probably disappointed with delivery times. | recency_vs_overall 3.67 | recency_vs_overall | 3.67 | REMOVED | A long gap since the last order does not show its reason; the data has no delivery or satisfaction column |
| 4 | A discount should bring them back. | median_frequency 1 | median_frequency | 1 invoice | REMOVED | One past order does not show how customers will respond to a discount; only an A/B test can show it |

**Result:** 9 sentences SUPPORTED, 11 REMOVED.
The removed sentences either claim something no column measures (loyalty, customer types, acquisition channels,
reasons, campaign results) or state a number or a wording the table does not support (27.2% for a share of 27.1%,
"they bought once" for a segment where not everyone did). Only SUPPORTED sentences are used in `segment_report.md`.
