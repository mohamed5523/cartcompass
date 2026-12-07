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
