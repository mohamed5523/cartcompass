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
HAND_CHECK_IDS = 'first, median-frequency and highest-frequency customer'
RFM = ['recency', 'frequency', 'monetary']
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']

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
