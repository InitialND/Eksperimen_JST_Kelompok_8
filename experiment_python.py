"""Eksperimen Perceptron vs Adaline pada NSL-KDD (KDDTest+) -- sesuai Bab II Metode Penelitian."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import re, io, time, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

ARFF = sys.argv[1] if len(sys.argv) > 1 else 'KDDTest+.arff'
LRS = [0.0001, 0.001, 0.01, 0.1]
SNAP = [10, 50, 100, 500]
SEEDS = [1, 2, 3, 4, 5]


def perceptron_epoch(X, y, perm, w, b, lr):
    """Satu epoch Perceptron online (label 0/1, aktivasi step), pembaruan hanya saat salah.
    Ditulis dengan Python + NumPy, sama seperti Adaline (satu versi implementasi)."""
    errors = 0
    for i in perm:
        xi = X[i]
        z = b + xi @ w
        err = y[i] - (1.0 if z >= 0.0 else 0.0)
        if err != 0.0:
            errors += 1
            w += (lr * err) * xi
            b += lr * err
    return errors, b

# ---------- 1. Akuisisi data ----------
txt = open(ARFF, encoding='utf8', errors='ignore').read()
cols = [a for a in re.findall(r"@attribute\s+'?([^'\s]+)'?\s", txt)]
rows = [l for l in txt.split('@data')[1].strip().splitlines() if l.strip() and not l.startswith('%')]
df = pd.read_csv(io.StringIO('\n'.join(rows)), header=None, names=cols, quotechar="'")
print('raw', df.shape)

# ---------- 2. Preprocessing ----------
assert df.isna().sum().sum() == 0
df = df.drop_duplicates().reset_index(drop=True)
df = df.drop(columns=['num_outbound_cmds'])
y01 = (df['class'] == 'anomaly').astype(int).to_numpy()
X = df.drop(columns='class')
cat = ['protocol_type', 'service', 'flag']
binc = ['land', 'logged_in', 'is_host_login', 'is_guest_login']
numc = [c for c in X.columns if c not in cat + binc]
Xoh = pd.get_dummies(X, columns=cat, dtype=float)
print('after cleaning', len(df), 'features', Xoh.shape[1], 'numeric', len(numc))
num_idx = [Xoh.columns.get_loc(c) for c in numc]
Xall = Xoh.to_numpy(dtype=np.float64)

def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, acc=accuracy_score(y, p), prec=precision_score(y, p, zero_division=0),
                rec=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0))

res, curves = [], {}
for seed in SEEDS:
    tr, te = train_test_split(np.arange(len(y01)), test_size=0.2, stratify=y01, random_state=seed)
    Xtr, Xte = Xall[tr].copy(), Xall[te].copy()
    mu, sd = Xtr[:, num_idx].mean(0), Xtr[:, num_idx].std(0)
    sd[sd == 0] = 1.0
    Xtr[:, num_idx] = (Xtr[:, num_idx] - mu) / sd
    Xte[:, num_idx] = (Xte[:, num_idx] - mu) / sd
    Xtr, Xte = np.ascontiguousarray(Xtr), np.ascontiguousarray(Xte)
    ytr, yte = y01[tr].astype(np.float64), y01[te]
    n, d = Xtr.shape
    for lr in LRS:
        w0 = np.random.default_rng(seed).normal(0, 0.01, d)       # inisialisasi sama untuk kedua model
        # ---- Perceptron (label {0,1}) ----
        rng = np.random.default_rng(seed * 100 + 1)
        w, b = w0.copy(), 0.0
        errs, cum = [], 0.0
        for ep in range(1, max(SNAP) + 1):
            perm = rng.permutation(n).tolist()
            t0 = time.perf_counter()
            e, b = perceptron_epoch(Xtr, ytr, perm, w, b, lr)
            cum += time.perf_counter() - t0
            errs.append(e)
            if ep in SNAP:
                pred = ((Xte @ w + b) >= 0).astype(int)
                res.append(dict(model='Perceptron', lr=lr, epochs=ep, seed=seed, time=cum, train_err=e / n, **metrics(yte, pred)))
        curves[('Perceptron', lr, seed)] = np.array(errs) / n
        # ---- Adaline (label {-1,+1}, batch gradient descent, gradien rata-rata) ----
        ys = 2 * ytr - 1
        w, b = w0.copy(), 0.0
        costs, cum = [], 0.0
        for ep in range(1, max(SNAP) + 1):
            t0 = time.perf_counter()
            z = Xtr @ w + b
            err = ys - z
            w = w + lr * (Xtr.T @ err) / n
            b = b + lr * err.mean()
            cum += time.perf_counter() - t0
            costs.append(0.5 * np.mean(err ** 2))
            if ep in SNAP:
                pred = ((Xte @ w + b) >= 0).astype(int)
                res.append(dict(model='Adaline', lr=lr, epochs=ep, seed=seed, time=cum, train_err=costs[-1], **metrics(yte, pred)))
        curves[('Adaline', lr, seed)] = np.array(costs)
    print('seed', seed, 'done', flush=True)

R = pd.DataFrame(res)
R.to_csv('hasil_py_per_pengulangan.csv', index=False)
S = R.groupby(['model', 'lr', 'epochs']).agg(
    acc=('acc', 'mean'), acc_sd=('acc', 'std'), prec=('prec', 'mean'), prec_sd=('prec', 'std'),
    rec=('rec', 'mean'), rec_sd=('rec', 'std'), f1=('f1', 'mean'), f1_sd=('f1', 'std'),
    time=('time', 'mean')).reset_index()
S.to_csv('hasil_py_ringkasan.csv', index=False)
np.savez('kurva_py.npz', **{f'{k[0]}_{k[1]}_{k[2]}': v for k, v in curves.items()})
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 100)
print(S.round(4).to_string())
