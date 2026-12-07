# CartCompass customer segments: report for the marketing team

**Summary.** The 4,317 identified customers of the online gift retailer split into **4 segments** by how
recently they bought, how often and how much. Each segment gets its own action (table in section 6). The segments are
**exploratory**: they describe past behaviour and do not show why customers behave this way or how they will respond.

Every number below is written by `segmentation.py` from the run; the tables are in `outputs/` and the figures in
`figures/`.

## 1. Problem

The team sends the same email to every customer. It needs a small number of segments it can recognise by behaviour,
each with a different action, and needs to know how far they can be trusted. At most 5 campaigns can run
per quarter (a project assumption, not a fact from the data).

## 2. Data

UCI Online Retail: invoice lines of a UK-based online gift retailer from 01 December 2010 to
09 December 2011; 541,909 rows and 4,372 customer IDs.

| Cleaning rule | Rows removed |
|---|---|
| Exact duplicate rows | 5,268 |
| No customer ID | 135,037 |
| Unit price zero or below | 40 |
| Customers with no purchase invoice or net spend of zero or below | 592 |

541,909 raw rows minus 140,937 removed rows = **400,972 rows used**. Rows
without a customer ID are 25.2% of the rows left after removing
duplicates and
16.5% of the positive sales value: **the segments do not cover that activity.** Cancellations are netted
against spend (5.8% of gross purchases) but never counted as visits. Every rule and its
trade-off is in `decision_log.md`.

## 3. Method

- **RFM per customer** at the snapshot date 2011-12-10 (one day after the last invoice in the data): recency =
  days since the last purchase, frequency = number of distinct purchase invoices, monetary = net spend in GBP. One row
  per customer, no missing values, all values above zero. Three customers were recomputed directly from their invoice
  lines and match the table:

| CustomerID | recency_by_hand | frequency_by_hand | monetary_by_hand | recency_table | frequency_table | monetary_table |
|---|---|---|---|---|---|---|
| 12347 | 3 | 7 | 4,310.00 | 3 | 7 | 4,310.00 |
| 12358 | 2 | 2 | 1,168.06 | 2 | 2 | 1,168.06 |
| 12748 | 1 | 209 | 28,405.56 | 1 | 209 | 28,405.56 |

- **Preparation:** log1p and then standard scaling, in one pipeline. Skew falls from
  1.25 / 12.05 / 21.59
  to -0.32 / 1.20 / 0.38
  (recency / frequency / monetary); after scaling every feature has mean 0 and standard deviation 1. The same
  pipeline is fitted once per snapshot and then only applied: in the migration check, transforming the final data
  leaves the earlier scaler unchanged (checked in code).
- **Clustering:** k-means (10 starts, seed 42); segments are numbered by median spend, highest first.

![RFM before and after preparation](figures/rfm_before_after.png)

## 4. Choice of k

| k | Inertia | Mean silhouette | Seed ARI mean | Seed ARI min | Subsample ARI mean | Subsample ARI min | Smallest segment (%) | Max negative silhouette (%) | Within 5 campaigns |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 4,813.438 | 0.338 | 0.998 | 0.993 | 0.978 | 0.908 | 17.443 | 3.251 | yes |
| 4 | 3,882.336 | 0.333 | 0.979 | 0.968 | 0.906 | 0.786 | 16.655 | 7.093 | yes |
| 5 | 3,228.880 | 0.319 | 0.978 | 0.950 | 0.878 | 0.655 | 7.876 | 5.294 | yes |
| 6 | 2,803.367 | 0.314 | 0.943 | 0.841 | 0.874 | 0.700 | 7.783 | 9.226 | no |
| 7 | 2,497.829 | 0.304 | 0.954 | 0.819 | 0.866 | 0.801 | 4.494 | 8.763 | no |
| 8 | 2,290.845 | 0.304 | 0.920 | 0.740 | 0.903 | 0.577 | 4.888 | 8.579 | no |

![Elbow](figures/elbow.png)
![Silhouette](figures/silhouette.png)

The elbow plot shows no sharp bend: inertia falls steadily from 4,813 at k = 3 to
2,291 at k = 8, so it cannot decide alone. The decision combines four kinds of evidence:

- **Silhouette:** k = 4 scores 0.333, almost the best value
  (0.338 at k = 3); higher k values score lower.
- **Stability:** with 5 other seeds the ARI is 0.979 on average (minimum
  0.968); on 20 subsamples of 80% of customers it is
  0.906 on average, but the lowest of the 20 subsamples gives
  0.786, so the border between two segments can move.
- **Size:** the smallest segment holds 16.7% of customers, large enough for a campaign.
- **Actionability:** four segments with four different actions fit the limit of 5 campaigns.

**Why not the others.** k = 3 is the most stable and has the best silhouette, but its middle segment
(39.2% of customers: 30 days, 3 invoices,
£960.19) mixes two groups that k = 4 separates and that need different actions: repeat buyers
(52 days, 4 invoices, £1,329.11)
and recent low spenders (20 days, 2 invoices,
£401.80). k = 5 has a lower silhouette (0.319), a less stable
result (subsample ARI mean 0.878, minimum 0.655),
a small top segment (7.9%) and uses all five campaign slots. k = 6 to 8 exceed the campaign limit, score
0.314 or less and are less stable (seed ARI minimum down to
0.740).

## 5. Validation results

**Per segment:**

| Segment | Name | Customers | Share (%) | Recency (days) | Frequency (invoices) | Monetary (GBP) | Recency vs overall | Frequency vs overall | Monetary vs overall | Mean silhouette | Negative silhouette (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Recent, very frequent, top spend | 719 | 16.66 | 9.00 | 10.00 | 3,550.70 | 0.18 | 5.00 | 5.43 | 0.29 | 7.09 |
| 2 | Average recency, repeat, above-average spend | 1,172 | 27.15 | 52.00 | 4.00 | 1,329.11 | 1.02 | 2.00 | 2.03 | 0.30 | 0.77 |
| 3 | Recent, occasional, low spend | 892 | 20.66 | 20.00 | 2.00 | 401.80 | 0.39 | 1.00 | 0.61 | 0.26 | 3.48 |
| 4 | Lapsed, mostly one-time, low spend | 1,534 | 35.53 | 187.00 | 1.00 | 296.86 | 3.67 | 0.50 | 0.45 | 0.42 | 0.00 |

Mean silhouette per segment ranges from 0.26 to 0.42;
the share of customers with a negative silhouette (closer to another segment than to their own) is at most
7.1% (segment 1).

**Alternative method.** Ward hierarchical clustering with 4 clusters on a random sample of
2,000 customers (seed 42; Ward needs all pairwise distances, so a sample keeps it fast):

| Segment | k-means customers | Ward customers | k-means share (%) | Ward share (%) | k-means median spend (GBP) | Ward median spend (GBP) |
|---|---|---|---|---|---|---|
| 1 | 321 | 338 | 16.05 | 16.90 | 3,611.31 | 3,403.99 |
| 2 | 551 | 706 | 27.55 | 35.30 | 1,298.66 | 1,086.08 |
| 3 | 417 | 478 | 20.85 | 23.90 | 405.04 | 351.59 |
| 4 | 711 | 478 | 35.55 | 23.90 | 300.85 | 217.98 |

Agreement with k-means on the same customers is moderate (ARI 0.506). Ward makes the lowest-value group much
smaller (23.9% vs 35.5%) and has the lower silhouette
(0.273 vs 0.328). Hierarchical clustering gives every customer a cluster, so there is no noise
share. Both methods put all 20 highest spenders of the sample in segment 1, so they treat the extreme
customers the same way. **Recommendation: k-means**, because it separates the segments better, is stable,
runs on all customers, and can place new customers into the existing segments, which a monthly refresh needs.

![Ward dendrogram](figures/dendrogram_sample.png)

**PCA view.** The first two components keep 94.0% of the variance (PC1 75.3%, PC2 18.7%).

![Segments in PCA 2D](figures/pca_segments.png)

**Unusual customers.** Isolation Forest on the scaled RFM features flags 44 customers
(1.0%). 43 of them have at least 20 invoices or £10,000 of net
spend (medians 44.0 invoices and £28,658.88),
all in segment 1: large buyers, possibly wholesale.
The remaining one: customer 16446 (segment 3) bought £168,472.50 and cancelled £168,469.60 (99.998%), leaving £2.90. The ten most unusual:

| CustomerID | Recency (days) | Frequency | Monetary (GBP) | Segment | Isolation Forest score |
|---|---|---|---|---|---|
| 18102 | 1 | 60 | 256,438.49 | 1 | -0.0966 |
| 15311 | 1 | 91 | 59,284.19 | 1 | -0.0940 |
| 12748 | 1 | 209 | 28,405.56 | 1 | -0.0879 |
| 14911 | 2 | 201 | 132,458.73 | 1 | -0.0865 |
| 14646 | 2 | 73 | 279,489.02 | 1 | -0.0850 |
| 17841 | 2 | 124 | 39,869.05 | 1 | -0.0775 |
| 13089 | 3 | 97 | 57,322.13 | 1 | -0.0745 |
| 13798 | 2 | 57 | 36,352.87 | 1 | -0.0676 |
| 16029 | 39 | 63 | 53,168.69 | 1 | -0.0659 |
| 14156 | 10 | 55 | 113,214.59 | 1 | -0.0640 |

**Decision:** all of them stay in their segments and are marked `is_unusual = 1` in `customer_segments.csv`; the full
list is in `outputs/unusual_customers.csv`. The large buyers go to the sales team to check for trade accounts, and the
large cancellation is passed on to be investigated. Leaving them out changes no segment median by more than
10.0% (the largest change is segment 1's median_frequency:
10.00 becomes 9.00).
Unusual means unusual, not wrong and not fraud.

**Migration over time.** RFM was built again at 2011-06-10, 6 months before the final
snapshot, from transactions before that date only. The scaler and k-means were fitted on that earlier table alone and
then applied, without refitting, to the final RFM table. The early segments:

| Early segment | Name (early medians) | Customers | Share (%) | Recency (days) | Frequency | Monetary (GBP) |
|---|---|---|---|---|---|---|
| 1 | Recent, very frequent, top spend | 314 | 11.26 | 9.00 | 8.00 | 2,861.78 |
| 2 | Average recency, repeat, above-average spend | 845 | 30.31 | 36.00 | 3.00 | 923.42 |
| 3 | Recent, occasional, average spend | 326 | 11.69 | 5.00 | 2.00 | 499.19 |
| 4 | Average recency, mostly one-time, low spend | 1,303 | 46.74 | 95.00 | 1.00 | 244.08 |

| Early segment \ final | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 1 | 297 | 17 | 0 | 0 |
| 2 | 340 | 426 | 15 | 64 |
| 3 | 68 | 159 | 11 | 87 |
| 4 | 76 | 416 | 92 | 718 |

Of the 2,786 customers present at both dates, 52.1% are in the same segment and 1,334 changed
segment.
1,151 moved to a higher-value segment and 183 to a lower one. Part of the upward movement is
mechanical: frequency and spend add up over time. For the customers present at both dates, the median frequency goes
from 2 to 3 invoices and the median spend from
£474.99 to £935.62, so the earlier model's segment
borders are crossed even when behaviour stays the same. 1,531 customers appear only after the early
date; they have no earlier segment and are reported apart
(segment 1: 87, segment 2: 397, segment 3: 258, segment 4: 789). 2 early customers
are missing at the final date because their net spend fell to zero or below. Agreement between the early model's
assignment of the final data and the final segments is ARI 0.556. Read this as indicative: one six-month
window only.

## 6. Segment action table

| Segment | Customers | Share | Key numbers (medians) | Action | Risk or caveat |
|---|---|---|---|---|---|
| 1. Recent, very frequent, top spend | 719 | 16.7% | 9 days since last order, 10 invoices, £3,550.70 (5.43x typical spend) | VIP care: early access to new ranges and a named account contact, no blanket discounts | 43 of the 44 unusual customers are here, each with at least 20 invoices or £10,000 of net spend (possibly wholesale); check they are not trade accounts before offering retail perks. Highest negative-silhouette share (7.1%). |
| 2. Average recency, repeat, above-average spend | 1,172 | 27.1% | 52 days since last order, 4 invoices, £1,329.11 (2.03x typical spend) | Keep-in-touch: a reminder email with the product ranges they bought before, sent before they go quiet | The middle half bought 29 to 82 days ago, so the segment holds both active customers and ones that are slowing down; the right reminder timing has to be tested. |
| 3. Recent, occasional, low spend | 892 | 20.7% | 20 days since last order, 2 invoices, £401.80 (0.61x typical spend) | Second-order nurture: a short email series with a small incentive on the next order | Lowest mean silhouette (0.26): for 54% of its customers the next-nearest segment is 2 and for 44% it is 4, so one more order or a few quiet months can move them. |
| 4. Lapsed, mostly one-time, low spend | 1,534 | 35.5% | 187 days since last order, 1 invoice, £296.86 (0.45x typical spend) | Low-cost win-back: one reactivation email, then a lower mailing frequency if there is no order | Largest segment (35.5%) with the lowest median spend (£296.86), and 28% of it bought more than once; the campaign cost could exceed the value won back. |

![Segment shares](figures/segment_shares.png)

**Descriptions** (drafted with an AI assistant from aggregated numbers only; only the sentences that passed the check in
`ai_verification_log.md` are kept):

- **1. Recent, very frequent, top spend:** These are your most valuable customers, with the highest median spend of the four segments. Their median customer last bought 9 days before the snapshot and placed 10 orders. They spend £3,550.70, about 5.4 times the typical customer.
- **2. Average recency, repeat, above-average spend:** They place a median of 4 orders and spend £1,329.11, about twice the typical customer. Their last order was 52 days ago, close to the typical customer's 51 days.
- **3. Recent, occasional, low spend:** These customers bought recently, a median of 20 days ago. They have a median of 2 orders and £401.80 of spend, below the typical £653.75.
- **4. Lapsed, mostly one-time, low spend:** This is the largest segment, with 35.5% of customers. Their last order was 187 days ago, 3.7 times longer than the typical customer.

## 7. Limitations

- The data has no true segments, so the result can only be checked with internal measures, stability and business
  judgement.
- One UK-based retailer from December 2010 to December 2011, with some wholesale-like buyers; the segments do not
  carry over to other businesses.
- Rows without a customer ID (25.2% of rows, 16.5% of
  positive sales value) are not segmented.
- There are no demographics, discounts, channels or reasons for purchase, so the descriptions cannot mention them.
- The segments are descriptive, not causal; no action has been tested, which needs an A/B test.
- The limit of 5 campaigns is a project assumption.
- k = 4 is stable on average, but the lowest of 20 subsamples gave an ARI of
  0.786.
- Returns of orders placed before December 2010 lower spend without their purchase in the data.
- The migration check covers one six-month window and is partly driven by spend and frequency adding up over time.

## 8. Next steps

1. Test each action against a hold-out group (A/B test) before rolling it out.
2. Refresh the segments monthly with the fitted pipeline and model, and watch the migration table.
3. Let the sales team review the 44 unusual customers and mark trade accounts.
4. Add product categories or channel data if they become available, to make the actions more specific.
