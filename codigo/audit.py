import sys
import numpy as np, pandas as pd

df = pd.read_csv(sys.argv[1])
print(df.shape); print(df.dtypes.to_string()); print("\nNULLS\n", df.isna().sum().to_string())
print("\ndup id:", df.id.duplicated().sum(), " dup question:", df.question.duplicated().sum())
df["close_date"] = pd.to_datetime(df.close_date)
print("dates", df.close_date.min(), df.close_date.max())
print("outcome", df.outcome_yes.value_counts().to_dict())
print("neg_risk", df.neg_risk.value_counts().to_dict())
print("volume describe\n", df.volume_usd.describe().to_string())
print("events: n unique", df.event.nunique(), " max markets/event", df.groupby("event").size().max())
print(df.groupby("event").size().sort_values(ascending=False).head(8).to_string())

p = df.yes_price_24h
print("\nprice24 ==0:", (p == 0).sum(), " ==1:", (p == 1).sum(), " <=.01:", (p <= .01).sum(), " >=.99:", (p >= .99).sum())
print("price24 distinct values:", p.nunique()); print(p.round(2).value_counts().head(8).to_string())
print("price outside [0,1]:", ((p < 0) | (p > 1)).sum())
print("per-year counts\n", df.groupby(df.close_date.dt.year).agg(n=("id", "size"), yes=("outcome_yes", "mean")).to_string())
print("per-year share extreme (<.1 or >=.9)\n",
      df.groupby(df.close_date.dt.year).yes_price_24h.apply(lambda s: ((s < .1) | (s >= .9)).mean()).to_string())

# Look-ahead check: price==1 with outcome 0 or price==0 with outcome 1 (already resolved before 24h?)
print("\nprice>=.99 & outcome 0:", ((p >= .99) & (df.outcome_yes == 0)).sum(),
      " price<=.01 & outcome 1:", ((p <= .01) & (df.outcome_yes == 1)).sum())
print("price==1:", (p == 1).sum(), "price==0:", (p == 0).sum())

# Metrics
def ll(pr, y, eps):
    pr = np.clip(pr, eps, 1 - eps)
    return -(y * np.log2(pr) + (1 - y) * np.log2(1 - pr))

y = df.outcome_yes.values
for eps in (1e-6, 0.005, 0.01, 0.02):
    print(f"eps={eps}: mean log loss bits = {ll(p.values, y, eps).mean():.4f}  | uniform = 1.0")
base = y.mean(); print("base-rate model bits:", -(base * np.log2(base) + (1 - base) * np.log2(1 - base)))

# Chronological 70/30 + logistic recalibration
from sklearn.linear_model import LogisticRegression
d = df.sort_values("close_date").reset_index(drop=True)
eps = 0.01
d["m"] = d.yes_price_24h.clip(eps, 1 - eps)
d["z"] = np.log(d.m / (1 - d.m))
k = int(.7 * len(d)); tr, te = d.iloc[:k], d.iloc[k:]
print("\ntrain", len(tr), tr.close_date.min().date(), tr.close_date.max().date(),
      "| test", len(te), te.close_date.min().date(), te.close_date.max().date())
print("train yes rate", tr.outcome_yes.mean(), "test yes rate", te.outcome_yes.mean())
print("events shared between train/test:", len(set(tr.event) & set(te.event)))
for C in (1e6, 1.0):
    lr = LogisticRegression(C=C).fit(tr[["z"]], tr.outcome_yes)
    ph = np.clip(lr.predict_proba(te[["z"]])[:, 1], eps, 1 - eps)
    Lm = ll(te.m.values, te.outcome_yes.values, eps).mean(); Lp = ll(ph, te.outcome_yes.values, eps).mean()
    print(f"C={C}: alpha={lr.intercept_[0]:.3f} beta={lr.coef_[0][0]:.3f}  L_m={Lm:.4f} L_phat={Lp:.4f} dL={Lm-Lp:+.5f}")
    gi = ll(te.m.values, te.outcome_yes.values, eps) - ll(ph, te.outcome_yes.values, eps)
    # block bootstrap by event
    ev = te.event.values; idx = pd.Series(range(len(te))).groupby(ev).apply(list).tolist()
    rng = np.random.default_rng(0); bs = []
    for _ in range(2000):
        pick = rng.integers(0, len(idx), len(idx)); bs.append(np.concatenate([gi[idx[i]] for i in pick]).mean())
    print("   bootstrap-by-event 95% CI for dL:", np.percentile(bs, [2.5, 97.5]).round(5), " n_events_test", len(idx))
print("test: n between .1 and .9:", ((te.m > .1) & (te.m < .9)).sum(), " n eligible .4-.6:", ((te.m >= .4) & (te.m <= .6)).sum())
print("last-test-era neg_risk share:", te.neg_risk.mean())
