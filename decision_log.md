# Decision log

Written by `segmentation.py`; every count comes from the run.

| Step | Decision | Reason | Rows |
|---|---|---|---|
| Data audit | Record the raw file before any change | 541,909 rows, 8 columns (InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country), invoices from 2010-12-01 08:26:00 to 2011-12-09 12:50:00, 4,372 distinct customer IDs. Missing values: Description 1,454, CustomerID 135,080. | 541,909 |
| Duplicates | Remove rows that repeat another row in every column | An invoice export should not hold the same line twice; keeping them would inflate spend. Trade-off: a customer who really scanned the same item twice in one invoice loses one line. | 5,268 |
| Missing customer ID | Remove rows with no CustomerID | They cannot be assigned to a customer. They are 25.2% of the rows left after removing duplicates and 16.5% of the positive sales value, which the segments do not cover. | 135,037 |
| Price zero or below | Remove lines with UnitPrice <= 0 | Free or adjustment lines carry no spend. Trade-off: 4 invoices made only of such lines no longer count as visits. | 40 |
| Cancellations and returns | Keep cancellation lines (InvoiceNo starting with C) only to net them against spend; they are never counted as visits | Monetary is what the customer kept. The cancelled value is 5.8% of gross purchases. Trade-off: a return of an order placed before December 2010 lowers spend without its purchase in the data. | 0 removed, 8,533 netted |
| Customers with no purchase or no net spend | Remove customers whose only lines are cancellations or whose net spend is zero or below | They have no visit or no spend to profile (for example a large order cancelled in full the same day). 54 customers. | 592 |
| Row reconciliation | Raw rows minus removed rows equals the rows used | 541,909 - 140,937 = 400,972 | 400,972 |
| Snapshot date | 2011-12-10, one day after the last invoice in the data | Taken from the data, not the computer clock, so every run gives the same recency. |  |
| Frequency | Number of distinct purchase invoices per customer | An invoice is one visit; counting product lines would treat a large basket as many visits. |  |
| Feature preparation | log1p, then StandardScaler, in one scikit-learn pipeline fitted once | Recency, frequency and monetary are right-skewed and on very different scales; k-means uses distances, so one large feature would decide alone. log1p comes first because scaling first would give negative values that log1p cannot handle well. |  |
| Unusual customers | Keep all 44 customers flagged by Isolation Forest in their segments, mark them with is_unusual = 1, and pass them to the sales team for review | 43 have at least 20 invoices or £10,000 of net spend: large, possibly wholesale buyers, and part of the most valuable customers. 1 other: customer 16446 (segment 3) bought £168,472.50 and cancelled £168,469.60 (99.998%), leaving £2.90; its net figures are what the data shows, but the large cancellation should be investigated. Leaving all flagged customers out changes no segment median by more than 10.0%. Unusual does not mean wrong or fraud. |  |
| Migration check | Earlier snapshot 2011-06-10 (6 months before the final one); pipeline and k-means fitted on the earlier RFM only and applied unchanged to the final RFM | Anything learned at the later date would leak information from the future. New customers have no earlier segment, so they are reported apart from the migration table. |  |
| AI-assisted descriptions | Only the aggregated profile table was shared; every drafted sentence was turned into a check against segment_profiles.csv | 9 sentences kept, 11 removed (claims no column measures, such as reasons, customer types, channels and predicted responses, and numbers or wording the table does not support). |  |
| Number of segments | k = 4 | Silhouette 0.333 is close to the best value (0.338 at k = 3), the result is stable (seed ARI mean 0.979, subsample ARI mean 0.906), the smallest segment holds 16.7% of customers, and four segments need four different actions within the limit of 5 campaigns. k = 3 merges two groups that need different actions; k = 5 to 8 are less stable, and k = 6 to 8 exceed the campaign limit. |  |
| Alternative method | Ward hierarchical clustering on a random sample of 2,000 customers (seed 42); k-means is kept | Ward on all customers needs a full distance matrix; the sample keeps it fast. Agreement with k-means is moderate (ARI 0.506), Ward has the lower silhouette (0.273 vs 0.328), and k-means can assign new customers with predict, which the monthly refresh needs. |  |
| Profile statistic | Medians in original units, and each median divided by the median of all customers | Spend is very skewed (skew 21.6); a mean would be pulled by a few very large buyers. |  |
| Segment names and actions | Names come from the ratios to the overall median (rules in describe_segment); each name maps to one action, and the code checks that no two segments share an action | Names describe behaviour the numbers show, not invented personas. |  |

## Cleaning counts

| Step | Rows |
|---|---|
| Raw rows | 541,909 |
| Exact duplicate rows | 5,268 |
| No customer ID | 135,037 |
| Unit price zero or below | 40 |
| Customers with no purchase invoice or net spend of zero or below | 592 |
| Rows used for RFM | 400,972 |
