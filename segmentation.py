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
AI_DIR = ROOT / 'ai'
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

# 10. Outputs
segment_names = profiles['name']
customer_segments = rfm.assign(segment=segments, segment_name=segment_names.reindex(segments).values,
                               is_unusual=unusual.astype(int), silhouette=sil.round(6))
customer_segments.to_csv(OUTPUTS / 'customer_segments.csv')
profiles.round(6).to_csv(OUTPUTS / 'segment_profiles.csv')
cleaning.to_csv(OUTPUTS / 'cleaning_counts.csv', index=False)
print('\nSaved outputs/rfm_features.csv, customer_segments.csv, segment_profiles.csv and the figures')

# 11. AI draft check: every sentence becomes a test against segment_profiles.csv
print('\n=== 11. AI draft verification ===')
P = profiles
shared = P[['name', 'customers', 'share_pct'] + [f'median_{c}' for c in RFM] + [f'{c}_vs_overall' for c in RFM]]
shared_md = md_table(shared.reset_index().round(2))
overall_md = ', '.join(f'{c} {overall[c]:,.2f}' for c in RFM)


def claim(column, supported, number, reason=''):
    return {'column': column, 'verdict': 'SUPPORTED' if supported else 'REMOVED', 'number': number, 'reason': reason}


second_spend = P['median_monetary'].drop(1).max()
checks = {
    'These are your most valuable customers, with the highest median spend of the four segments.':
        claim('median_monetary', P['median_monetary'].idxmax() == 1,
              f"{P.loc[1, 'median_monetary']:,.2f} vs next highest {second_spend:,.2f}"),
    'Their median customer last bought 9 days before the snapshot and placed 10 orders.':
        claim('median_recency, median_frequency', P.loc[1, 'median_recency'] == 9 and P.loc[1, 'median_frequency'] == 10,
              f"{P.loc[1, 'median_recency']:.0f} days, {P.loc[1, 'median_frequency']:.0f} invoices"),
    'They spend £3,550.70, about 5.4 times the typical customer.':
        claim('median_monetary, monetary_vs_overall', P.loc[1, 'median_monetary'] == 3550.70
              and round(P.loc[1, 'monetary_vs_overall'], 1) == 5.4,
              f"median {P.loc[1, 'median_monetary']:,.2f} (middle half {spread_by_segment.loc[1, ('monetary', 0.25)]:,.2f} "
              f"to {spread_by_segment.loc[1, ('monetary', 0.75)]:,.2f}), ratio {P.loc[1, 'monetary_vs_overall']:.2f}",
              'Read as the typical (median) customer of the segment against the typical customer overall'),
    'They are highly loyal to the brand.':
        claim('median_frequency', False, f"{P.loc[1, 'median_frequency']:.0f} invoices",
              'Repeat purchases are not a measure of loyalty or attitude; the data has no such column'),
    'They will respond well to exclusive previews of new ranges.':
        claim('median_frequency, median_recency', False,
              f"{P.loc[1, 'median_frequency']:.0f} invoices, {P.loc[1, 'median_recency']:.0f} days",
              'Past purchases do not show how anyone will respond to a campaign; there is no campaign data'),
    'This is a steady group of 1,172 customers, 27.2% of the base.':
        claim('customers, share_pct', P.loc[2, 'customers'] == 1172 and round(P.loc[2, 'share_pct'], 1) == 27.2,
              f"{P.loc[2, 'customers']:,} customers, {P.loc[2, 'share_pct']:.4f}%",
              'The share is 27.1% to one decimal, not 27.2%, and no column measures "steady"'),
    'They place a median of 4 orders and spend £1,329.11, about twice the typical customer.':
        claim('median_frequency, median_monetary, monetary_vs_overall', P.loc[2, 'median_frequency'] == 4
              and P.loc[2, 'median_monetary'] == 1329.11 and round(P.loc[2, 'monetary_vs_overall']) == 2,
              f"{P.loc[2, 'median_frequency']:.0f} invoices, {P.loc[2, 'median_monetary']:,.2f}, "
              f"ratio {P.loc[2, 'monetary_vs_overall']:.2f}"),
    "Their last order was 52 days ago, close to the typical customer's 51 days.":
        claim('median_recency, recency_vs_overall', P.loc[2, 'median_recency'] == 52 and overall['recency'] == 51,
              f"median {P.loc[2, 'median_recency']:.0f} vs {overall['recency']:.0f} days, ratio "
              f"{P.loc[2, 'recency_vs_overall']:.2f}",
              'Read as the typical customer of the segment against the typical customer'),
    'Most of them are small businesses that restock regularly.':
        claim('median_frequency', False, f"{P.loc[2, 'median_frequency']:.0f} invoices",
              'The data has no customer type and no purchase-interval column'),
    'They are at risk of churning in the next quarter.':
        claim('recency_vs_overall', False, f"{P.loc[2, 'recency_vs_overall']:.2f}",
              'A prediction about the future; recency equal to the typical customer does not show a risk'),
    'These customers bought recently, a median of 20 days ago.':
        claim('median_recency, recency_vs_overall',
              P.loc[3, 'median_recency'] == 20 and P.loc[3, 'recency_vs_overall'] < 0.5,
              f"{P.loc[3, 'median_recency']:.0f} days, ratio {P.loc[3, 'recency_vs_overall']:.2f}"),
    'They are new customers who have only just discovered the shop.':
        claim('median_frequency', False, f"{P.loc[3, 'median_frequency']:.0f} invoices",
              'The table has no first-purchase date, and a median of 2 invoices means at least half have bought twice'),
    'They have a median of 2 orders and £401.80 of spend, below the typical £653.75.':
        claim('median_frequency, median_monetary',
              P.loc[3, 'median_frequency'] == 2 and P.loc[3, 'median_monetary'] == 401.80
              and overall['monetary'] == 653.75,
              f"{P.loc[3, 'median_frequency']:.0f} invoices, {P.loc[3, 'median_monetary']:,.2f} "
              f"vs {overall['monetary']:,.2f}"),
    'Many of them found the shop through social media.':
        claim('median_recency, median_frequency', False,
              f"{P.loc[3, 'median_recency']:.0f} days, {P.loc[3, 'median_frequency']:.0f} invoices",
              'Recency and frequency say nothing about how customers found the shop; the data has no channel column'),
    'A small incentive will turn them into repeat buyers.':
        claim('median_frequency', False, f"{P.loc[3, 'median_frequency']:.0f} invoices",
              'The median customer already has 2 invoices, and the effect of an incentive is a predicted result that '
              'only an A/B test can show'),
    'This is the largest segment, with 35.5% of customers.':
        claim('share_pct', P['share_pct'].idxmax() == 4 and round(P.loc[4, 'share_pct'], 1) == 35.5,
              f"{P.loc[4, 'share_pct']:.2f}%, next largest {P['share_pct'].drop(4).max():.2f}%"),
    'They bought once and spent £296.86.':
        claim('median_frequency, median_monetary', one_invoice_share[4] == 1 and P.loc[4, 'median_monetary'] == 296.86,
              f"median {P.loc[4, 'median_frequency']:.0f} invoice, but only {one_invoice_share[4]:.1%} of the segment have "
              f"exactly 1; median spend {P.loc[4, 'median_monetary']:,.2f}",
              '"They bought once" is said of everyone, and more than a quarter of the segment bought more than once'),
    'Their last order was 187 days ago, 3.7 times longer than the typical customer.':
        claim('median_recency, recency_vs_overall',
              P.loc[4, 'median_recency'] == 187 and round(P.loc[4, 'recency_vs_overall'], 1) == 3.7,
              f"median {P.loc[4, 'median_recency']:.0f} days, ratio {P.loc[4, 'recency_vs_overall']:.2f}",
              'Read as the typical customer of the segment against the typical customer'),
    'They were probably disappointed with delivery times.':
        claim('recency_vs_overall', False, f"{P.loc[4, 'recency_vs_overall']:.2f}",
              'A long gap since the last order does not show its reason; the data has no delivery or satisfaction column'),
    'A discount should bring them back.':
        claim('median_frequency', False, f"{P.loc[4, 'median_frequency']:.0f} invoice",
              'One past order does not show how customers will respond to a discount; only an A/B test can show it'),
}
claim_rows, segment_of = [], None
for line in (AI_DIR / 'draft.md').read_text(encoding='utf-8').splitlines():
    if line.startswith('## Segment'):
        segment_of = int(line.split()[2].rstrip(':'))
    elif line.strip():
        sentence, source = line.rsplit(' (', 1)
        assert sentence in checks, sentence
        claim_rows.append({'segment': segment_of, 'sentence': sentence, 'ai_stated_source': source.rstrip(')'),
                           **checks[sentence]})
claims = pd.DataFrame(claim_rows)
assert len(claims) == len(checks)
assert set(claims.loc[claims['sentence'].str.contains('27.2%|They bought once'), 'verdict']) == {'REMOVED'}
print(claims['verdict'].value_counts().to_dict())
print(claims[['segment', 'verdict', 'sentence']].to_string(index=False))
claims.to_csv(OUTPUTS / 'ai_claim_checks.csv', index=False)
kept_text = claims[claims['verdict'] == 'SUPPORTED'].groupby('segment')['sentence'].apply(' '.join)
log_decision('AI-assisted descriptions', 'Only the aggregated profile table was shared; every drafted sentence was turned '
             'into a check against segment_profiles.csv',
             f"{(claims['verdict'] == 'SUPPORTED').sum()} sentences kept, {(claims['verdict'] == 'REMOVED').sum()} removed "
             '(claims no column measures, such as reasons, customer types, channels and predicted responses, and '
             'numbers or wording the table does not support).')

# 12. Decision log, verification log and report
print('\n=== 12. Written outputs ===')
k_view = k_table.reset_index()[['k', 'inertia', 'mean_silhouette', 'seed_ari_mean', 'seed_ari_min',
                                'subsample_ari_mean', 'subsample_ari_min', 'smallest_share',
                                'max_negative_silhouette_share', 'fits_campaign_limit']]
k_view['smallest_share'] = k_view['smallest_share'] * 100
k_view['max_negative_silhouette_share'] = k_view['max_negative_silhouette_share'] * 100
k_view.columns = ['k', 'Inertia', 'Mean silhouette', 'Seed ARI mean', 'Seed ARI min', 'Subsample ARI mean',
                  'Subsample ARI min', 'Smallest segment (%)', 'Max negative silhouette (%)', 'Within 5 campaigns']
k_view['Within 5 campaigns'] = k_view['Within 5 campaigns'].map({True: 'yes', False: 'no'})
k3_mid, k4 = k3.loc[2], profiles
k5_small = k5['share_pct'].min()
assert k5['share_pct'].idxmin() == 1
higher_k = k_table.loc[[k for k in K_RANGE if k > MAX_CAMPAIGNS]]
log_decision('Number of segments', f'k = {FINAL_K}',
             f"Silhouette {chosen['mean_silhouette']:.3f} is close to the best value "
             f"({k_table['mean_silhouette'].max():.3f} at k = {k_table['mean_silhouette'].idxmax()}), the result is "
             f"stable (seed ARI mean {chosen['seed_ari_mean']:.3f}, "
             f"subsample ARI mean {chosen['subsample_ari_mean']:.3f}), the smallest segment holds "
             f"{chosen['smallest_share']:.1%} of customers, and four segments need four different actions within the limit "
             f'of {MAX_CAMPAIGNS} campaigns. k = 3 merges two groups that need different actions; k = 5 to 8 are less '
             'stable, and k = 6 to 8 exceed the campaign limit.')
log_decision('Alternative method', f'Ward hierarchical clustering on a random sample of {HIER_SAMPLE_SIZE:,} customers '
             f'(seed {SEED}); k-means is kept',
             f'Ward on all customers needs a full distance matrix; the sample keeps it fast. Agreement with k-means is '
             f'moderate (ARI {ward_ari:.3f}), Ward has the lower silhouette ({ward_sil:.3f} vs '
             f'{kmeans_sil_sample:.3f}), and '
             'k-means can assign new customers with predict, which the monthly refresh needs.')
log_decision('Profile statistic', 'Medians in original units, and each median divided by the median of all customers',
             f"Spend is very skewed (skew {spread.loc['monetary', 'skew_raw']:.1f}); a mean would be pulled by a few very "
             'large buyers.')
log_decision('Segment names and actions', 'Names come from the ratios to the overall median (rules in describe_segment); '
             'each name maps to one action, and the code checks that no two segments share an action',
             'Names describe behaviour the numbers show, not invented personas.')

decision_md = '# Decision log\n\nWritten by `segmentation.py`; every count comes from the run.\n\n' + md_table(
    pd.DataFrame(decisions).rename(columns=str.capitalize)) + '\n\n## Cleaning counts\n\n' + md_table(
    pd.concat([pd.DataFrame([{'rule': 'Raw rows', 'rows_removed': audit['rows']}]), cleaning,
               pd.DataFrame([{'rule': 'Rows used for RFM', 'rows_removed': used_rows}])]).rename(
        columns={'rule': 'Step', 'rows_removed': 'Rows'})) + '\n'
(ROOT / 'decision_log.md').write_text(decision_md, encoding='utf-8')

claims_view = claims[['segment', 'sentence', 'ai_stated_source', 'column', 'number', 'verdict', 'reason']].copy()
claims_view.columns = ['Segment', 'Sentence', 'AI stated source', 'Column checked', 'Number', 'Verdict', 'Reason']
ai_md = f"""# AI verification log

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

Overall medians: {overall_md}.

{shared_md}

## 2. Prompt

{(AI_DIR / 'prompt.md').read_text(encoding='utf-8').strip()}

## 3. Draft received

{(AI_DIR / 'draft.md').read_text(encoding='utf-8').strip()}

## 4. Verification, sentence by sentence

{md_table(claims_view)}

**Result:** {(claims['verdict'] == 'SUPPORTED').sum()} sentences SUPPORTED, {(claims['verdict'] == 'REMOVED').sum()} REMOVED.
The removed sentences either claim something no column measures (loyalty, customer types, acquisition channels,
reasons, campaign results) or state a number or a wording the table does not support (27.2% for a share of 27.1%,
"they bought once" for a segment where not everyone did). Only SUPPORTED sentences are used in `segment_report.md`.
"""
(ROOT / 'ai_verification_log.md').write_text(ai_md, encoding='utf-8')

action_rows = []
caveats = {
    1: f"{(flagged.loc[large, 'segment'] == 1).sum()} of the {unusual.sum()} unusual customers are here, each with at least "
       f"{LARGE_BUYER_INVOICES} invoices or £{LARGE_BUYER_SPEND:,} of net spend (possibly wholesale); check they are not "
       f"trade accounts before offering retail perks. Highest negative-silhouette share "
       f"({profiles.loc[1, 'negative_silhouette_pct']:.1f}%).",
    2: f"The middle half bought {spread_by_segment.loc[2, ('recency', 0.25)]:.0f} to "
       f"{spread_by_segment.loc[2, ('recency', 0.75)]:.0f} days ago, so the segment holds both active customers and ones "
       'that are slowing down; the right reminder timing has to be tested.',
    3: f"Lowest mean silhouette ({profiles.loc[3, 'mean_silhouette']:.2f}): for {neighbours.loc[3, 2]:.0%} of its customers "
       f"the next-nearest segment is 2 and for {neighbours.loc[3, 4]:.0%} it is 4, so one more order or a few quiet months "
       'can move them.',
    4: f"Largest segment ({profiles.loc[4, 'share_pct']:.1f}%) with the lowest median spend "
       f"(£{profiles.loc[4, 'median_monetary']:,.2f}), and {1 - one_invoice_share[4]:.0%} of it bought more than once; the "
       'campaign cost could exceed the value won back.',
}
for seg, row in profiles.iterrows():
    action_rows.append({'Segment': f"{seg}. {row['name']}", 'Customers': f"{row['customers']:,}",
                        'Share': f"{row['share_pct']:.1f}%",
                        'Key numbers (medians)': f"{row['median_recency']:.0f} days since last order, "
                                                 f"{row['median_frequency']:.0f} "
                                                 f"invoice{'s' if row['median_frequency'] != 1 else ''}, "
                                                 f"£{row['median_monetary']:,.2f} "
                                                 f"({row['monetary_vs_overall']:.2f}x typical spend)",
                        'Action': row['action'], 'Risk or caveat': caveats[seg]})
action_md = md_table(pd.DataFrame(action_rows))
profile_view = profiles[['name', 'customers', 'share_pct', 'median_recency', 'median_frequency', 'median_monetary',
                         'recency_vs_overall', 'frequency_vs_overall', 'monetary_vs_overall', 'mean_silhouette',
                         'negative_silhouette_pct']].reset_index()
profile_view.columns = ['Segment', 'Name', 'Customers', 'Share (%)', 'Recency (days)', 'Frequency (invoices)',
                        'Monetary (GBP)', 'Recency vs overall', 'Frequency vs overall', 'Monetary vs overall',
                        'Mean silhouette', 'Negative silhouette (%)']
compare_view = compare.reset_index().rename(columns={'index': 'segment'})[
    ['segment', 'kmeans_customers', 'ward_customers', 'kmeans_share_pct', 'ward_share_pct', 'kmeans_median_monetary',
     'ward_median_monetary']]
compare_view.columns = ['Segment', 'k-means customers', 'Ward customers', 'k-means share (%)', 'Ward share (%)',
                        'k-means median spend (GBP)', 'Ward median spend (GBP)']
top_view = flagged.head(ISO_TOP_N).reset_index()[['CustomerID', 'recency', 'frequency', 'monetary', 'segment', 'score']]
top_view['CustomerID'] = top_view['CustomerID'].astype(str)
top_view['score'] = top_view['score'].map(lambda v: f'{v:.4f}')
top_view.columns = ['CustomerID', 'Recency (days)', 'Frequency', 'Monetary (GBP)', 'Segment', 'Isolation Forest score']
early_view = early_profiles[['name', 'customers', 'share_pct', 'median_recency', 'median_frequency',
                             'median_monetary']].reset_index()
early_view.columns = ['Early segment', 'Name (early medians)', 'Customers', 'Share (%)', 'Recency (days)',
                      'Frequency', 'Monetary (GBP)']
migration_view = migration.reset_index().rename(columns={'segment_at_early_snapshot': 'Early segment \\ final'})
migration_view.columns = [str(c) for c in migration_view.columns]
up_moves = sum(migration.loc[a, b] for a in migration.index for b in migration.columns if b < a)
down_moves = sum(migration.loc[a, b] for a in migration.index for b in migration.columns if b > a)
new_by_segment = new_customers.value_counts().sort_index()

report = f"""# CartCompass customer segments: report for the marketing team

**Summary.** The {len(rfm):,} identified customers of the online gift retailer split into **{FINAL_K} segments** by how
recently they bought, how often and how much. Each segment gets its own action (table in section 6). The segments are
**exploratory**: they describe past behaviour and do not show why customers behave this way or how they will respond.

Every number below is written by `segmentation.py` from the run; the tables are in `outputs/` and the figures in
`figures/`.

## 1. Problem

The team sends the same email to every customer. It needs a small number of segments it can recognise by behaviour,
each with a different action, and needs to know how far they can be trusted. At most {MAX_CAMPAIGNS} campaigns can run
per quarter (a project assumption, not a fact from the data).

## 2. Data

UCI Online Retail: invoice lines of a UK-based online gift retailer from {audit['first_invoice']:%d %B %Y} to
{audit['last_invoice']:%d %B %Y}; {audit['rows']:,} rows and {audit['customers']:,} customer IDs.

{md_table(cleaning.rename(columns={'rule': 'Cleaning rule', 'rows_removed': 'Rows removed'}))}

{audit['rows']:,} raw rows minus {cleaning['rows_removed'].sum():,} removed rows = **{used_rows:,} rows used**. Rows
without a customer ID are {no_id_rows / (audit['rows'] - clean_steps[0][1]):.1%} of the rows left after removing
duplicates and
{uncovered_value:.1%} of the positive sales value: **the segments do not cover that activity.** Cancellations are netted
against spend ({cancelled_value / gross_value:.1%} of gross purchases) but never counted as visits. Every rule and its
trade-off is in `decision_log.md`.

## 3. Method

- **RFM per customer** at the snapshot date {snapshot.date()} (one day after the last invoice in the data): recency =
  days since the last purchase, frequency = number of distinct purchase invoices, monetary = net spend in GBP. One row
  per customer, no missing values, all values above zero. Three customers were recomputed directly from their invoice
  lines and match the table:

{md_table(hand_check.astype({'CustomerID': str}))}

- **Preparation:** log1p and then standard scaling, in one pipeline. Skew falls from
  {' / '.join(f"{spread.loc[c, 'skew_raw']:.2f}" for c in RFM)}
  to {' / '.join(f"{spread.loc[c, 'skew_after']:.2f}" for c in RFM)}
  (recency / frequency / monetary); after scaling every feature has mean 0 and standard deviation 1. The same
  pipeline is fitted once per snapshot and then only applied: in the migration check, transforming the final data
  leaves the earlier scaler unchanged (checked in code).
- **Clustering:** k-means ({N_INIT} starts, seed {SEED}); segments are numbered by median spend, highest first.

![RFM before and after preparation](figures/rfm_before_after.png)

## 4. Choice of k

{md_table(k_view, 3)}

![Elbow](figures/elbow.png)
![Silhouette](figures/silhouette.png)

The elbow plot shows no sharp bend: inertia falls steadily from {k_table.loc[3, 'inertia']:,.0f} at k = 3 to
{k_table.loc[8, 'inertia']:,.0f} at k = 8, so it cannot decide alone. The decision combines four kinds of evidence:

- **Silhouette:** k = {FINAL_K} scores {chosen['mean_silhouette']:.3f}, almost the best value
  ({k_table['mean_silhouette'].max():.3f} at k = {k_table['mean_silhouette'].idxmax()}); higher k values score lower.
- **Stability:** with {len(STABILITY_SEEDS)} other seeds the ARI is {chosen['seed_ari_mean']:.3f} on average (minimum
  {chosen['seed_ari_min']:.3f}); on {N_SUBSAMPLES} subsamples of {SUBSAMPLE_FRAC:.0%} of customers it is
  {chosen['subsample_ari_mean']:.3f} on average, but the lowest of the {N_SUBSAMPLES} subsamples gives
  {chosen['subsample_ari_min']:.3f}, so the border between two segments can move.
- **Size:** the smallest segment holds {chosen['smallest_share']:.1%} of customers, large enough for a campaign.
- **Actionability:** four segments with four different actions fit the limit of {MAX_CAMPAIGNS} campaigns.

**Why not the others.** k = 3 is the most stable and has the best silhouette, but its middle segment
({k3_mid['share_pct']:.1f}% of customers: {k3_mid['median_recency']:.0f} days, {k3_mid['median_frequency']:.0f} invoices,
£{k3_mid['median_monetary']:,.2f}) mixes two groups that k = 4 separates and that need different actions: repeat buyers
({k4.loc[2, 'median_recency']:.0f} days, {k4.loc[2, 'median_frequency']:.0f} invoices, £{k4.loc[2, 'median_monetary']:,.2f})
and recent low spenders ({k4.loc[3, 'median_recency']:.0f} days, {k4.loc[3, 'median_frequency']:.0f} invoices,
£{k4.loc[3, 'median_monetary']:,.2f}). k = 5 has a lower silhouette ({k_table.loc[5, 'mean_silhouette']:.3f}), a less stable
result (subsample ARI mean {k_table.loc[5, 'subsample_ari_mean']:.3f}, minimum {k_table.loc[5, 'subsample_ari_min']:.3f}),
a small top segment ({k5_small:.1f}%) and uses all five campaign slots. k = 6 to 8 exceed the campaign limit, score
{higher_k['mean_silhouette'].max():.3f} or less and are less stable (seed ARI minimum down to
{higher_k['seed_ari_min'].min():.3f}).

## 5. Validation results

**Per segment:**

{md_table(profile_view, 2)}

Mean silhouette per segment ranges from {profiles['mean_silhouette'].min():.2f} to {profiles['mean_silhouette'].max():.2f};
the share of customers with a negative silhouette (closer to another segment than to their own) is at most
{profiles['negative_silhouette_pct'].max():.1f}% (segment {profiles['negative_silhouette_pct'].idxmax()}).

**Alternative method.** Ward hierarchical clustering with {FINAL_K} clusters on a random sample of
{HIER_SAMPLE_SIZE:,} customers (seed {SEED}; Ward needs all pairwise distances, so a sample keeps it fast):

{md_table(compare_view, 2)}

Agreement with k-means on the same customers is moderate (ARI {ward_ari:.3f}). Ward makes the lowest-value group much
smaller ({compare.loc[4, 'ward_share_pct']:.1f}% vs {compare.loc[4, 'kmeans_share_pct']:.1f}%) and has the lower silhouette
({ward_sil:.3f} vs {kmeans_sil_sample:.3f}). Hierarchical clustering gives every customer a cluster, so there is no noise
share. Both methods put all {TOP_SPENDERS_CHECKED} highest spenders of the sample in segment 1, so they treat the extreme
customers the same way. **Recommendation: k-means**, because it separates the segments better, is stable,
runs on all customers, and can place new customers into the existing segments, which a monthly refresh needs.

![Ward dendrogram](figures/dendrogram_sample.png)

**PCA view.** The first two components keep {ratio.sum():.1%} of the variance (PC1 {ratio[0]:.1%}, PC2 {ratio[1]:.1%}).

![Segments in PCA 2D](figures/pca_segments.png)

**Unusual customers.** Isolation Forest on the scaled RFM features flags {unusual.sum()} customers
({unusual.mean():.1%}). {large.sum()} of them have at least {LARGE_BUYER_INVOICES} invoices or £{LARGE_BUYER_SPEND:,} of net
spend (medians {flagged.loc[large, 'frequency'].median():.1f} invoices and £{flagged.loc[large, 'monetary'].median():,.2f}),
all in segment 1: large buyers, possibly wholesale.
{'The remaining one' if len(odd) == 1 else f'The other {len(odd)}'}: {odd_text}. The ten most unusual:

{md_table(top_view, 2)}

**Decision:** all of them stay in their segments and are marked `is_unusual = 1` in `customer_segments.csv`; the full
list is in `outputs/unusual_customers.csv`. The large buyers go to the sales team to check for trade accounts, and the
large cancellation is passed on to be investigated. Leaving them out changes no segment median by more than
{median_shift:.1%} (the largest change is segment {shift_where[0]}'s {shift_where[1]}:
{profiles.loc[shift_where]:,.2f} becomes {without.loc[shift_where]:,.2f}).
Unusual means unusual, not wrong and not fraud.

**Migration over time.** RFM was built again at {early_snapshot.date()}, {MIGRATION_MONTHS_BACK} months before the final
snapshot, from transactions before that date only. The scaler and k-means were fitted on that earlier table alone and
then applied, without refitting, to the final RFM table. The early segments:

{md_table(early_view, 2)}

{md_table(migration_view)}

Of the {len(both):,} customers present at both dates, {stayed:.1%} are in the same segment and {changed:,} changed
segment.
{up_moves:,} moved to a higher-value segment and {down_moves:,} to a lower one. Part of the upward movement is
mechanical: frequency and spend add up over time. For the customers present at both dates, the median frequency goes
from {growth.loc['frequency', 'early']:.0f} to {growth.loc['frequency', 'final']:.0f} invoices and the median spend from
£{growth.loc['monetary', 'early']:,.2f} to £{growth.loc['monetary', 'final']:,.2f}, so the earlier model's segment
borders are crossed even when behaviour stays the same. {len(new_customers):,} customers appear only after the early
date; they have no earlier segment and are reported apart
({', '.join(f'segment {k}: {v}' for k, v in new_by_segment.items())}). {len(gone)} early customers
are missing at the final date because their net spend fell to zero or below. Agreement between the early model's
assignment of the final data and the final segments is ARI {agreement:.3f}. Read this as indicative: one six-month
window only.

## 6. Segment action table

{action_md}

![Segment shares](figures/segment_shares.png)

**Descriptions** (drafted with an AI assistant from aggregated numbers only; only the sentences that passed the check in
`ai_verification_log.md` are kept):

{chr(10).join(f"- **{seg}. {profiles.loc[seg, 'name']}:** {text}" for seg, text in kept_text.items())}

## 7. Limitations

- The data has no true segments, so the result can only be checked with internal measures, stability and business
  judgement.
- One UK-based retailer from December 2010 to December 2011, with some wholesale-like buyers; the segments do not
  carry over to other businesses.
- Rows without a customer ID ({no_id_rows / (audit['rows'] - clean_steps[0][1]):.1%} of rows, {uncovered_value:.1%} of
  positive sales value) are not segmented.
- There are no demographics, discounts, channels or reasons for purchase, so the descriptions cannot mention them.
- The segments are descriptive, not causal; no action has been tested, which needs an A/B test.
- The limit of {MAX_CAMPAIGNS} campaigns is a project assumption.
- k = {FINAL_K} is stable on average, but the lowest of {N_SUBSAMPLES} subsamples gave an ARI of
  {chosen['subsample_ari_min']:.3f}.
- Returns of orders placed before December 2010 lower spend without their purchase in the data.
- The migration check covers one six-month window and is partly driven by spend and frequency adding up over time.

## 8. Next steps

1. Test each action against a hold-out group (A/B test) before rolling it out.
2. Refresh the segments monthly with the fitted pipeline and model, and watch the migration table.
3. Let the sales team review the {unusual.sum()} unusual customers and mark trade accounts.
4. Add product categories or channel data if they become available, to make the actions more specific.
"""
(ROOT / 'segment_report.md').write_text(report, encoding='utf-8')
print('Saved decision_log.md, ai_verification_log.md and segment_report.md')
print(f'Run time: {time.time() - start:.1f} seconds')
