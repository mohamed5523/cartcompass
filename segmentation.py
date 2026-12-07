import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# configuration: every value that steers the analysis
ROOT = Path(__file__).resolve().parent
RAW_FILE = ROOT / 'data' / 'raw' / 'Online Retail.xlsx'
CSV_COPY = ROOT / 'data' / 'online_retail.csv'
OUTPUTS = ROOT / 'outputs'
FIGURES = ROOT / 'figures'
SEED = 42
K_RANGE = range(3, 9)
MAX_CAMPAIGNS = 5
MIN_SEGMENT_SHARE = 0.05
MIN_MEAN_ARI = 0.85
FINAL_K = 4
N_INIT = 10
STABILITY_SEEDS = [1, 2, 3, 4, 5]
N_SUBSAMPLES = 20
SUBSAMPLE_FRAC = 0.8
HIER_SAMPLE_SIZE = 2000
ISO_CONTAMINATION = 0.01
ISO_TOP_N = 10
ISO_N_ESTIMATORS = 200
LARGE_BUYER_INVOICES = 20
LARGE_BUYER_SPEND = 10000
TOP_SPENDERS_CHECKED = 20
DENDROGRAM_LEAVES = 30
MIGRATION_MONTHS_BACK = 6
HAND_CHECK_IDS = 'first, median-frequency and highest-frequency customer'
RFM = ['recency', 'frequency', 'monetary']
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
RECENCY_WORDS = [(2, 'Lapsed'), (0.5, 'Average recency'), (0, 'Recent')]
FREQ_WORDS = [(4, 'very frequent'), (1.5, 'repeat'), (0.75, 'occasional'), (0, 'mostly one-time')]
SPEND_WORDS = [(4, 'top spend'), (1.5, 'above-average spend'), (0.75, 'average spend'), (0, 'low spend')]
ACTIONS = {
    'Recent, very frequent, top spend':
        'VIP care: early access to new ranges and a named account contact, no blanket discounts',
    'Average recency, repeat, above-average spend':
        'Keep-in-touch: a reminder email with the product ranges they bought before, sent before they go quiet',
    'Recent, occasional, low spend':
        'Second-order nurture: a short email series with a small incentive on the next order',
    'Lapsed, mostly one-time, low spend':
        'Low-cost win-back: one reactivation email, then a lower mailing frequency if there is no order',
}

start = time.time()
OUTPUTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.3})
pd.set_option('display.width', 140)
pd.set_option('display.max_columns', 20)
versions = {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__,
            'scikit-learn': sklearn.__version__, 'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__}
print('Versions:', versions)
decisions = []


def log_decision(step, decision, reason, rows=''):
    decisions.append({'step': step, 'decision': decision, 'reason': reason,
                      'rows': f'{rows:,}' if isinstance(rows, int) else rows})


def md_table(frame, floatfmt=2):
    frame = frame.copy()
    for col in frame.columns:
        if pd.api.types.is_float_dtype(frame[col]):
            frame[col] = frame[col].map(lambda v: '' if pd.isna(v) else f'{v:,.{floatfmt}f}')
        elif pd.api.types.is_integer_dtype(frame[col]):
            frame[col] = frame[col].map(lambda v: f'{v:,}')
    lines = ['| ' + ' | '.join(map(str, frame.columns)) + ' |', '|' + '---|' * len(frame.columns)]
    lines += ['| ' + ' | '.join(map(str, row)) + ' |' for row in frame.itertuples(index=False)]
    return '\n'.join(lines)


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=130, bbox_inches='tight')
    plt.close(fig)


# 1. Load and audit the raw file
def load_raw():
    if CSV_COPY.exists():
        return pd.read_csv(CSV_COPY, dtype={'InvoiceNo': str, 'StockCode': str, 'Description': str, 'Country': str},
                           parse_dates=['InvoiceDate'])
    raw = pd.read_excel(RAW_FILE, dtype={'InvoiceNo': str, 'StockCode': str, 'Description': str})
    raw.to_csv(CSV_COPY, index=False)
    return raw


print('\n=== 1. Data audit ===')
raw = load_raw()
audit = {'rows': len(raw), 'columns': list(raw.columns), 'first_invoice': raw['InvoiceDate'].min(),
         'last_invoice': raw['InvoiceDate'].max(), 'customers': raw['CustomerID'].nunique()}
print(f"Raw rows: {audit['rows']:,} | columns: {audit['columns']}")
print(f"Date range: {audit['first_invoice']} to {audit['last_invoice']} | distinct customer IDs: {audit['customers']:,}")
print(raw.dtypes.to_string())
missing = raw.isna().sum()
print('Missing values per column:', missing[missing > 0].to_dict())
cancel_rows = raw['InvoiceNo'].str.startswith('C')
print(f"Invoices starting with C (cancellations): {cancel_rows.sum():,} rows | "
      f"negative quantity: {(raw['Quantity'] < 0).sum():,} rows | "
      f"unit price <= 0: {(raw['UnitPrice'] <= 0).sum():,} rows | other letter prefixes: "
      f"{sorted(raw.loc[raw['InvoiceNo'].str.match(r'^[A-BD-Z]'), 'InvoiceNo'].unique())}")


# 2. Cleaning, with one decision-log entry per rule
def clean(raw):
    data = raw.copy()
    data['amount'] = data['Quantity'] * data['UnitPrice']
    steps = []
    before = len(data)
    data = data.drop_duplicates(subset=raw.columns.tolist())
    steps.append(('Exact duplicate rows', before - len(data)))

    no_id = data['CustomerID'].isna()
    positive = (data['Quantity'] > 0) & (data['UnitPrice'] > 0)
    uncovered_value = data.loc[no_id & positive, 'amount'].sum() / data.loc[positive, 'amount'].sum()
    steps.append(('No customer ID', int(no_id.sum())))
    data = data[~no_id]

    non_positive_price = data['UnitPrice'] <= 0
    steps.append(('Unit price zero or below', int(non_positive_price.sum())))
    invoices_before = data['InvoiceNo'].nunique()
    data = data[~non_positive_price].copy()
    invoices_lost = invoices_before - data['InvoiceNo'].nunique()
    data['CustomerID'] = data['CustomerID'].astype(int)
    data['is_cancellation'] = data['InvoiceNo'].str.startswith('C')
    return data, steps, uncovered_value, int(no_id.sum()), invoices_lost


def build_rfm(transactions, snapshot):
    # frequency counts purchase invoices (visits), spend is net of cancellations
    purchases = transactions[~transactions['is_cancellation']]
    last_purchase = purchases.groupby('CustomerID')['InvoiceDate'].max().dt.normalize()
    rfm = pd.DataFrame({'recency': (snapshot - last_purchase).dt.days,
                        'frequency': purchases.groupby('CustomerID')['InvoiceNo'].nunique()})
    net = transactions.groupby('CustomerID')['amount'].sum().round(2)
    rfm = rfm.reindex(net.index)
    rfm['monetary'] = net
    keep = rfm['frequency'].notna() & (rfm['monetary'] > 0)
    dropped = rfm.index[~keep]
    rfm = rfm[keep].astype({'recency': int, 'frequency': int}).sort_index()
    rfm.index.name = 'CustomerID'
    return rfm, dropped


print('\n=== 2. Cleaning ===')
clean_rows, clean_steps, uncovered_value, no_id_rows, invoices_lost = clean(raw)
snapshot = clean_rows['InvoiceDate'].max().normalize() + pd.Timedelta(days=1)
rfm, dropped_customers = build_rfm(clean_rows, snapshot)
dropped_rows = int(clean_rows['CustomerID'].isin(dropped_customers).sum())
clean_steps.append(('Customers with no purchase invoice or net spend of zero or below', dropped_rows))
used_rows = int(clean_rows['CustomerID'].isin(rfm.index).sum())
cancel_used = int(clean_rows.loc[clean_rows['CustomerID'].isin(rfm.index), 'is_cancellation'].sum())
cleaning = pd.DataFrame(clean_steps, columns=['rule', 'rows_removed'])
print(cleaning.to_string(index=False))
assert audit['rows'] - cleaning['rows_removed'].sum() == used_rows
print(f"Raw rows {audit['rows']:,} - removed {cleaning['rows_removed'].sum():,} = rows used for RFM {used_rows:,} "
      f"(of which {cancel_used:,} cancellation lines netted against spend)")
print(f'Share of rows without customer ID: {no_id_rows / (audit["rows"] - clean_steps[0][1]):.2%} | '
      f'share of positive sales value without customer ID: {uncovered_value:.2%}')
cancelled_value = -clean_rows.loc[clean_rows['is_cancellation'] & clean_rows['CustomerID'].isin(rfm.index), 'amount'].sum()
gross_value = clean_rows.loc[~clean_rows['is_cancellation'] & clean_rows['CustomerID'].isin(rfm.index), 'amount'].sum()
print(f'Cancelled value netted: {cancelled_value:,.2f} of gross purchases {gross_value:,.2f} '
      f'({cancelled_value / gross_value:.2%})')

log_decision('Data audit', 'Record the raw file before any change',
             f"{audit['rows']:,} rows, {len(audit['columns'])} columns ({', '.join(audit['columns'])}), invoices from "
             f"{audit['first_invoice']} to {audit['last_invoice']}, {audit['customers']:,} distinct customer IDs. Missing "
             f"values: {', '.join(f'{c} {n:,}' for c, n in missing[missing > 0].items())}.", audit['rows'])
log_decision('Duplicates', 'Remove rows that repeat another row in every column',
             'An invoice export should not hold the same line twice; keeping them would inflate spend. Trade-off: a '
             'customer who really scanned the same item twice in one invoice loses one line.', clean_steps[0][1])
log_decision('Missing customer ID', 'Remove rows with no CustomerID',
             f'They cannot be assigned to a customer. They are {no_id_rows / (audit["rows"] - clean_steps[0][1]):.1%} of '
             f'the rows left after removing duplicates and {uncovered_value:.1%} of the positive sales value, which the '
             'segments do not cover.',
             clean_steps[1][1])
log_decision('Price zero or below', 'Remove lines with UnitPrice <= 0',
             f'Free or adjustment lines carry no spend. Trade-off: {invoices_lost} invoices made only of such lines '
             'no longer count as visits.', clean_steps[2][1])
log_decision('Cancellations and returns', 'Keep cancellation lines (InvoiceNo starting with C) only to net them against '
             'spend; they are never counted as visits',
             f'Monetary is what the customer kept. The cancelled value is {cancelled_value / gross_value:.1%} of gross '
             'purchases. Trade-off: a return of an order placed before December 2010 lowers spend without its purchase '
             'in the data.', f'0 removed, {cancel_used:,} netted')
log_decision('Customers with no purchase or no net spend', 'Remove customers whose only lines are cancellations or '
             'whose net spend is zero or below',
             f'They have no visit or no spend to profile (for example a large order cancelled in full the same day). '
             f'{len(dropped_customers)} customers.', dropped_rows)
log_decision('Row reconciliation', 'Raw rows minus removed rows equals the rows used',
             f"{audit['rows']:,} - {cleaning['rows_removed'].sum():,} = {used_rows:,}", used_rows)

# 3. RFM table
print('\n=== 3. RFM table ===')
print(f'Snapshot date: {snapshot.date()} (last invoice date in the data plus one day)')
assert rfm.index.is_unique and not rfm.isna().any().any() and (rfm > 0).all().all()
print(f'{len(rfm):,} customers, one row each, no missing values, all RFM values > 0')
print(rfm.describe().round(2).to_string())
rfm.to_csv(OUTPUTS / 'rfm_features.csv')

check_ids = [rfm.index[0], (rfm['frequency'] - rfm['frequency'].median()).abs().idxmin(), rfm['frequency'].idxmax()]
hand_rows = []
for customer in check_ids:
    lines = clean_rows[clean_rows['CustomerID'] == customer]
    bought = lines[~lines['is_cancellation']]
    by_hand = {'recency': (snapshot - bought['InvoiceDate'].max().normalize()).days,
               'frequency': len(set(bought['InvoiceNo'])),
               'monetary': round(float((lines['Quantity'] * lines['UnitPrice']).sum()), 2)}
    table = rfm.loc[customer].astype(float)
    hand_rows.append({'CustomerID': customer, **{f'{k}_by_hand': v for k, v in by_hand.items()},
                      **{f'{k}_table': rfm.loc[customer, k] for k in RFM}})
    assert by_hand['recency'] == table['recency'] and by_hand['frequency'] == table['frequency']
    assert np.isclose(by_hand['monetary'], table['monetary'])
hand_check = pd.DataFrame(hand_rows)
hand_check.to_csv(OUTPUTS / 'hand_check.csv', index=False)
print(f'Hand check ({HAND_CHECK_IDS}):')
print(hand_check.to_string(index=False))
log_decision('Snapshot date', f'{snapshot.date()}, one day after the last invoice in the data',
             'Taken from the data, not the computer clock, so every run gives the same recency.')
log_decision('Frequency', 'Number of distinct purchase invoices per customer',
             'An invoice is one visit; counting product lines would treat a large basket as many visits.')


# 4. Feature preparation
def make_feature_pipeline():
    # log1p first to pull in the long right tails, then put the three features on one scale
    return make_pipeline(FunctionTransformer(np.log1p, feature_names_out='one-to-one'), StandardScaler())


print('\n=== 4. Feature preparation ===')
prep = make_feature_pipeline().fit(rfm[RFM])
X = prep.transform(rfm[RFM])
spread = pd.DataFrame({'skew_raw': rfm[RFM].skew(), 'std_raw': rfm[RFM].std(),
                       'skew_after': pd.DataFrame(X, columns=RFM).skew().values,
                       'mean_after': X.mean(axis=0), 'std_after': X.std(axis=0)})
print(spread.round(3).to_string())
assert np.allclose(X.mean(axis=0), 0, atol=1e-9) and np.allclose(X.std(axis=0), 1)
log_decision('Feature preparation', 'log1p, then StandardScaler, in one scikit-learn pipeline fitted once',
             'Recency, frequency and monetary are right-skewed and on very different scales; k-means uses distances, '
             'so one large feature would decide alone. log1p comes first because scaling first would give negative '
             'values that log1p cannot handle well.')

fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for i, feature in enumerate(RFM):
    axes[0, i].hist(rfm[feature], bins=50, color=COLORS[0])
    axes[0, i].set_title(f'{feature} before (skew {spread.loc[feature, "skew_raw"]:.2f})')
    axes[1, i].hist(X[:, i], bins=50, color=COLORS[1])
    axes[1, i].set_title(f'{feature} after log1p + scaling (skew {spread.loc[feature, "skew_after"]:.2f})')
    axes[0, i].set_xlabel({'recency': 'days', 'frequency': 'invoices', 'monetary': 'net spend (GBP)'}[feature])
    axes[1, i].set_xlabel('standard deviations')
    axes[0, i].set_ylabel('customers')
    axes[1, i].set_ylabel('customers')
fig.suptitle('RFM distributions before and after the preparation pipeline')
save_figure(fig, 'rfm_before_after.png')

# 5. Choosing k
print('\n=== 5. Choosing k ===')


def fit_kmeans(features, k, seed=SEED):
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(features)


def stability(features, k, reference):
    seed_ari = [adjusted_rand_score(reference, fit_kmeans(features, k, s).labels_) for s in STABILITY_SEEDS]
    rng = np.random.default_rng(SEED)
    sub_ari = []
    for _ in range(N_SUBSAMPLES):
        rows = rng.choice(len(features), size=int(SUBSAMPLE_FRAC * len(features)), replace=False)
        sub_ari.append(adjusted_rand_score(reference[rows], fit_kmeans(features[rows], k).labels_))
    return seed_ari, sub_ari


k_rows, k_labels = [], {}
for k in K_RANGE:
    model = fit_kmeans(X, k)
    k_labels[k] = model.labels_
    sizes = np.bincount(model.labels_)
    k_rows.append({'k': k, 'inertia': model.inertia_, 'mean_silhouette': silhouette_score(X, model.labels_),
                   'smallest_share': sizes.min() / len(X), 'fits_campaign_limit': k <= MAX_CAMPAIGNS})
k_table = pd.DataFrame(k_rows).set_index('k')
for k in K_RANGE:
    seed_ari, sub_ari = stability(X, k, k_labels[k])
    k_table.loc[k, ['seed_ari_mean', 'seed_ari_min', 'subsample_ari_mean', 'subsample_ari_min']] = [
        np.mean(seed_ari), np.min(seed_ari), np.mean(sub_ari), np.min(sub_ari)]
    neg = pd.Series(silhouette_samples(X, k_labels[k]) < 0).groupby(k_labels[k]).mean()
    k_table.loc[k, 'max_negative_silhouette_share'] = neg.max()
print(k_table.round(4).to_string())
k_table.round(6).to_csv(OUTPUTS / 'k_selection.csv')

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(k_table.index, k_table['inertia'], marker='o', color=COLORS[0])
ax.axvline(FINAL_K, color='#666666', linestyle=':', label=f'chosen k = {FINAL_K}')
ax.set_title('Elbow method: k-means inertia by number of segments')
ax.set_xlabel('number of segments (k)')
ax.set_ylabel('inertia (sum of squared distances, scaled units)')
ax.legend()
save_figure(fig, 'elbow.png')
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(k_table.index, k_table['mean_silhouette'], marker='o', color=COLORS[1])
ax.axvline(FINAL_K, color='#666666', linestyle=':', label=f'chosen k = {FINAL_K}')
ax.set_title('Mean silhouette score by number of segments')
ax.set_xlabel('number of segments (k)')
ax.set_ylabel('mean silhouette (-1 to 1)')
ax.legend()
save_figure(fig, 'silhouette.png')

chosen = k_table.loc[FINAL_K]
assert k_table['mean_silhouette'].idxmax() == 3 and k_table['subsample_ari_mean'].idxmax() == 3
assert (k_table.loc[5:, 'mean_silhouette'] < chosen['mean_silhouette']).all()
assert (k_table.loc[5:, 'subsample_ari_mean'] < chosen['subsample_ari_mean']).all()
assert (k_table.loc[6:, 'seed_ari_min'] < chosen['seed_ari_min']).all()
assert FINAL_K <= MAX_CAMPAIGNS and chosen['smallest_share'] >= MIN_SEGMENT_SHARE
assert chosen['seed_ari_mean'] >= MIN_MEAN_ARI and chosen['subsample_ari_mean'] >= MIN_MEAN_ARI
print(f'Chosen k = {FINAL_K}: silhouette {chosen["mean_silhouette"]:.4f}, seed ARI min {chosen["seed_ari_min"]:.4f}, '
      f'subsample ARI min {chosen["subsample_ari_min"]:.4f}, smallest segment {chosen["smallest_share"]:.1%}')


# 6. Final segments, profiles and names
def order_by_spend(frame, labels):
    # segment 1 is the highest median spend, so the numbering does not depend on the k-means seed
    order = frame.groupby(labels)['monetary'].median().sort_values(ascending=False).index
    return pd.Series(labels, index=frame.index).map({old: new for new, old in enumerate(order, start=1)}).to_numpy()


def describe_segment(ratio):
    recency = next(word for limit, word in RECENCY_WORDS if ratio['recency'] >= limit)
    frequency = next(word for limit, word in FREQ_WORDS if ratio['frequency'] >= limit)
    spend = next(word for limit, word in SPEND_WORDS if ratio['monetary'] >= limit)
    return f'{recency}, {frequency}, {spend}'


def profile(frame, labels):
    overall = frame[RFM].median()
    table = frame.groupby(labels)[RFM].median()
    table.columns = [f'median_{c}' for c in RFM]
    table['median_monetary'] = table['median_monetary'].map(lambda v: round(v, 2))
    table.insert(0, 'customers', pd.Series(labels).value_counts().sort_index().values)
    table.insert(1, 'share_pct', table['customers'] / len(frame) * 100)
    for c in RFM:
        table[f'{c}_vs_overall'] = table[f'median_{c}'] / overall[c]
    table['name'] = [describe_segment({c: row[f'{c}_vs_overall'] for c in RFM}) for _, row in table.iterrows()]
    table.index.name = 'segment'
    return table, overall


print('\n=== 6. Final segments ===')
final_model = fit_kmeans(X, FINAL_K)
segments = order_by_spend(rfm, final_model.labels_)
profiles, overall = profile(rfm, segments)
assert profiles['name'].is_unique and set(profiles['name']) <= set(ACTIONS)
profiles['action'] = profiles['name'].map(ACTIONS)
assert profiles['action'].is_unique
assert profiles['customers'].sum() == len(rfm) and np.isclose(profiles['share_pct'].sum(), 100)
sil = silhouette_samples(X, segments)
profiles['mean_silhouette'] = pd.Series(sil).groupby(segments).mean().values
profiles['negative_silhouette_pct'] = pd.Series(sil < 0).groupby(segments).mean().values * 100
print('Overall medians:', overall.to_dict())
print(profiles.drop(columns='action').round(2).to_string())
direct = rfm.groupby(segments)[RFM].median()
assert np.allclose(direct.values, profiles[[f'median_{c}' for c in RFM]].values.astype(float), atol=0.005)
print('Profile medians match a direct calculation on rfm_features.csv for every segment')
assert profiles['mean_silhouette'].idxmin() == 3 and profiles['negative_silhouette_pct'].idxmax() == 1
label_to_segment = dict(zip(final_model.labels_, segments))
second_nearest = pd.Series([label_to_segment[i] for i in np.argsort(final_model.transform(X), axis=1)[:, 1]])
neighbours = second_nearest.groupby(segments).value_counts(normalize=True).unstack(fill_value=0)
print('Share of each segment whose second-nearest centre is another segment:')
print(neighbours.round(3).to_string())
spread_by_segment = rfm.groupby(segments)[RFM].quantile([0.25, 0.75]).unstack()
one_invoice_share = (rfm['frequency'] == 1).groupby(segments).mean()
print('Share of customers with exactly one invoice per segment:', one_invoice_share.round(4).to_dict())

k3 = profile(rfm, order_by_spend(rfm, k_labels[3]))[0]
k5 = profile(rfm, order_by_spend(rfm, k_labels[5]))[0]
print('\nk = 3 profile (for the rejection reason):')
print(k3.drop(columns='name').round(2).to_string())
print('k = 5 profile:')
print(k5.drop(columns='name').round(2).to_string())

# 7. Alternative method: Ward hierarchical clustering on a random sample
print('\n=== 7. Hierarchical clustering on a sample ===')
sample = np.random.default_rng(SEED).choice(len(X), size=HIER_SAMPLE_SIZE, replace=False)
ward = AgglomerativeClustering(n_clusters=FINAL_K, linkage='ward').fit(X[sample])
ward_labels = order_by_spend(rfm.iloc[sample], ward.labels_)
compare = pd.DataFrame({'kmeans_customers': pd.Series(segments[sample]).value_counts().sort_index(),
                        'ward_customers': pd.Series(ward_labels).value_counts().sort_index()})
compare['kmeans_share_pct'] = compare['kmeans_customers'] / HIER_SAMPLE_SIZE * 100
compare['ward_share_pct'] = compare['ward_customers'] / HIER_SAMPLE_SIZE * 100
compare['ward_median_monetary'] = rfm.iloc[sample].groupby(ward_labels)['monetary'].median()
compare['kmeans_median_monetary'] = rfm.iloc[sample].groupby(segments[sample])['monetary'].median()
ward_ari = adjusted_rand_score(segments[sample], ward_labels)
ward_sil = silhouette_score(X[sample], ward_labels)
kmeans_sil_sample = silhouette_score(X[sample], segments[sample])
top_spenders = rfm.iloc[sample]['monetary'].rank(ascending=False) <= TOP_SPENDERS_CHECKED
top_in_ward = pd.Series(ward_labels[top_spenders.to_numpy()]).value_counts().to_dict()
top_in_kmeans = pd.Series(segments[sample][top_spenders.to_numpy()]).value_counts().to_dict()
print(compare.round(2).to_string())
print(f'ARI k-means vs Ward on the sample: {ward_ari:.4f} | silhouette on the sample: k-means {kmeans_sil_sample:.4f}, '
      f'Ward {ward_sil:.4f}')
print(f'{TOP_SPENDERS_CHECKED} highest spenders of the sample: Ward segments {top_in_ward} | '
      f'k-means segments {top_in_kmeans}')
assert top_in_ward == top_in_kmeans == {1: TOP_SPENDERS_CHECKED}
assert ward_sil < kmeans_sil_sample and 0.4 <= ward_ari < 0.75
compare.round(6).to_csv(OUTPUTS / 'method_comparison.csv')
fig, ax = plt.subplots(figsize=(10, 5))
dendrogram(linkage(X[sample], method='ward'), truncate_mode='lastp', p=DENDROGRAM_LEAVES, ax=ax, color_threshold=0,
           above_threshold_color=COLORS[0])
ax.set_title(f'Ward dendrogram on a random sample of {HIER_SAMPLE_SIZE:,} customers (last {DENDROGRAM_LEAVES} merges)')
ax.set_xlabel('cluster (number of customers in brackets)')
ax.set_ylabel('Ward merge distance (scaled units)')
save_figure(fig, 'dendrogram_sample.png')

# 8. PCA view and Isolation Forest
print('\n=== 8. PCA and unusual customers ===')
pca = PCA(n_components=2).fit(X)
pcs = pca.transform(X)
ratio = pca.explained_variance_ratio_
print(f'PCA explained variance: PC1 {ratio[0]:.4f}, PC2 {ratio[1]:.4f}, total {ratio.sum():.4f}')
iso = IsolationForest(n_estimators=ISO_N_ESTIMATORS, contamination=ISO_CONTAMINATION, random_state=SEED).fit(X)
unusual = iso.predict(X) == -1
iso_score = iso.decision_function(X)
flagged = rfm[unusual].assign(segment=segments[unusual], score=iso_score[unusual]).sort_values('score')
print(f'Isolation Forest flagged {unusual.sum()} customers ({unusual.mean():.2%})')
print('Most unusual customers:')
print(flagged.head(ISO_TOP_N).round(4).to_string())
flagged_by_segment = pd.Series(segments[unusual]).value_counts().reindex(profiles.index, fill_value=0)
flag_profile = rfm[unusual][RFM].median()
print('Flagged customers per segment:', flagged_by_segment.to_dict(), '| flagged medians:', flag_profile.to_dict())
without = profile(rfm[~unusual], segments[~unusual])[0]
shift = (without[[f'median_{c}' for c in RFM]] / profiles[[f'median_{c}' for c in RFM]] - 1).abs()
median_shift = shift.max().max()
shift_where = shift.stack().idxmax()
print(f'Largest change of a segment median when the flagged customers are left out: {median_shift:.2%} '
      f'(segment {shift_where[0]}, {shift_where[1]}: {profiles.loc[shift_where]:,.2f} -> {without.loc[shift_where]:,.2f})')
gross = clean_rows[~clean_rows['is_cancellation']].groupby('CustomerID')['amount'].sum()
cancelled = -clean_rows[clean_rows['is_cancellation']].groupby('CustomerID')['amount'].sum()
flagged['gross_purchases'] = gross.reindex(flagged.index).round(2)
flagged['cancelled'] = cancelled.reindex(flagged.index).fillna(0).round(2)
large = (flagged['frequency'] >= LARGE_BUYER_INVOICES) | (flagged['monetary'] >= LARGE_BUYER_SPEND)
flagged['review_group'] = np.where(large, 'large buyer', 'small net spend')
odd = flagged[~large]
print(f'Flagged with at least {LARGE_BUYER_INVOICES} invoices or {LARGE_BUYER_SPEND:,} net spend: {large.sum()} '
      f'(segments {flagged.loc[large, "segment"].value_counts().to_dict()})')
print('Other flagged customers:')
print(odd[RFM + ['segment', 'gross_purchases', 'cancelled']].to_string())
flagged.round(4).to_csv(OUTPUTS / 'unusual_customers.csv')
odd_text = '; '.join(f'customer {cid} (segment {row.segment}) bought £{row.gross_purchases:,.2f} and cancelled '
                     f'£{row.cancelled:,.2f} ({row.cancelled / row.gross_purchases:.3%}), leaving £{row.monetary:,.2f}'
                     for cid, row in odd.iterrows())
log_decision('Unusual customers', f'Keep all {unusual.sum()} customers flagged by Isolation Forest in their segments, '
             'mark them with is_unusual = 1, and pass them to the sales team for review',
             f'{large.sum()} have at least {LARGE_BUYER_INVOICES} invoices or £{LARGE_BUYER_SPEND:,} of net spend: large, '
             f'possibly wholesale buyers, and part of the most valuable customers. {len(odd)} other: {odd_text}; its net '
             'figures are what the data shows, but the large cancellation should be investigated. Leaving all flagged '
             f'customers out changes no segment median by more than {median_shift:.1%}. Unusual does not mean wrong '
             'or fraud.')

fig, ax = plt.subplots(figsize=(9, 6.5))
for seg in profiles.index:
    mask = segments == seg
    ax.scatter(pcs[mask, 0], pcs[mask, 1], s=10, alpha=0.55, color=COLORS[seg - 1],
               label=f'{seg}. {profiles.loc[seg, "name"]} ({profiles.loc[seg, "share_pct"]:.0f}%)')
ax.scatter(pcs[unusual, 0], pcs[unusual, 1], s=40, facecolors='none', edgecolors='black', linewidths=0.8,
           label=f'Flagged by Isolation Forest ({unusual.sum()})')
ax.set_title(f'Customer segments (k = {FINAL_K}) in PCA 2D')
ax.set_xlabel(f'PC1 ({ratio[0]:.1%} of variance)')
ax.set_ylabel(f'PC2 ({ratio[1]:.1%} of variance)')
ax.legend(fontsize=8, loc='best')
save_figure(fig, 'pca_segments.png')

fig, ax = plt.subplots(figsize=(9, 4.5))
labels_text = [f'{s}. {profiles.loc[s, "name"]}' for s in profiles.index][::-1]
values = profiles['share_pct'].values[::-1]
bars = ax.barh(labels_text, values, color=[COLORS[s - 1] for s in profiles.index][::-1])
for bar, value, n in zip(bars, values, profiles['customers'].values[::-1]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, f'{value:.1f}% ({n:,})', va='center', fontsize=9)
ax.set_title('Share of customers by segment')
ax.set_xlabel('share of customers (%)')
ax.set_xlim(0, values.max() * 1.25)
ax.grid(axis='y', visible=False)
save_figure(fig, 'segment_shares.png')

# 9. Migration check: model learned on the earlier snapshot only
print('\n=== 9. Migration check ===')
early_snapshot = snapshot - pd.DateOffset(months=MIGRATION_MONTHS_BACK)
early_rows = clean_rows[clean_rows['InvoiceDate'] < early_snapshot]
assert early_rows['InvoiceDate'].max() < early_snapshot
early_rfm, early_dropped = build_rfm(early_rows, early_snapshot)
early_prep = make_feature_pipeline().fit(early_rfm[RFM])
early_scaler_mean = early_prep[-1].mean_.copy()
early_model = fit_kmeans(early_prep.transform(early_rfm[RFM]), FINAL_K)
early_order = early_rfm.groupby(early_model.labels_)['monetary'].median().sort_values(ascending=False).index
relabel = {old: new for new, old in enumerate(early_order, start=1)}
early_segments = pd.Series(early_model.labels_, index=early_rfm.index).map(relabel)
later_segments = pd.Series(early_model.predict(early_prep.transform(rfm[RFM])), index=rfm.index).map(relabel)
assert np.array_equal(early_prep[-1].mean_, early_scaler_mean)
assert np.allclose(early_scaler_mean, np.log1p(early_rfm[RFM]).mean().values)
assert len(early_model.labels_) == len(early_rfm)
early_profiles = profile(early_rfm, early_segments.to_numpy())[0]
both = early_segments.index.intersection(later_segments.index)
migration = pd.crosstab(early_segments[both], later_segments[both])
migration.index.name, migration.columns.name = 'segment_at_early_snapshot', 'segment_at_final_snapshot'
new_customers = later_segments.drop(both)
gone = early_segments.index.difference(rfm.index)
assert set(gone) <= set(dropped_customers)
growth = pd.DataFrame({'early': early_rfm.loc[both, RFM].median(), 'final': rfm.loc[both, RFM].median()})
stayed = (early_segments[both] == later_segments[both]).mean()
changed = int((early_segments[both] != later_segments[both]).sum())
agreement = adjusted_rand_score(segments, later_segments.loc[rfm.index])
print(f'Early snapshot {early_snapshot.date()}: {len(early_rfm):,} customers from {len(early_rows):,} rows '
      f'(last row {early_rows["InvoiceDate"].max()})')
print('Early segment profiles (names from the early medians):')
print(early_profiles.drop(columns='name').round(2).assign(name=early_profiles['name']).to_string())
print(migration.to_string())
print(f'Present at both dates: {len(both):,} | same segment: {stayed:.1%} | changed segment: {changed:,} | '
      f'new after the early snapshot: {len(new_customers):,} | early customers missing at the final snapshot: {len(gone)}')
print('New customers by later segment:', new_customers.value_counts().sort_index().to_dict())
print('Medians of the customers present at both dates (early vs final):', growth.to_dict())
print('Scaler of the early pipeline unchanged after transforming the final RFM:',
      np.array_equal(early_prep[-1].mean_, early_scaler_mean))
print(f'ARI between the early model applied to the final data and the final segments: {agreement:.4f}')
migration.to_csv(OUTPUTS / 'migration_table.csv')
log_decision('Migration check', f'Earlier snapshot {early_snapshot.date()} ({MIGRATION_MONTHS_BACK} months before the '
             'final one); pipeline and k-means fitted on the earlier RFM only and applied unchanged to the final RFM',
             'Anything learned at the later date would leak information from the future. New customers have no earlier '
             'segment, so they are reported apart from the migration table.')
