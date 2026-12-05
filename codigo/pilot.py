"""Piloto identico do plano em cada base: recalibracao logistica, split cronologico 70/30,
log loss em bits, dL, bootstrap por evento, identidade Kelly == dL."""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 0.0005


def ll(p, y):
    return -(y * np.log2(p) + (1 - y) * np.log2(1 - p))


def run(path, label, eps=EPS, B=2000):
    d = pd.read_csv(path)
    d = d.dropna(subset=["m24"]).sort_values("close_ts").reset_index(drop=True)
    d["m"] = d.m24.clip(eps, 1 - eps)
    y = d.y.values
    n = len(d)
    ext = ((d.m < .1) | (d.m >= .9)).mean()
    mid = ((d.m > .1) & (d.m < .9)).sum()
    k = int(.7 * n)
    tr, te = d.iloc[:k], d.iloc[k:]
    z = np.log(d.m / (1 - d.m)).values
    lr = LogisticRegression(C=1e6).fit(z[:k, None], y[:k])
    ph = np.clip(lr.predict_proba(z[k:, None])[:, 1], eps, 1 - eps)
    mt, yt = te.m.values, y[k:]
    Lm, Lp = ll(mt, yt).mean(), ll(ph, yt).mean()
    gi = ll(mt, yt) - ll(ph, yt)
    # identidade: crescimento Kelly realizado por evento
    fy = np.maximum(0, (ph - mt) / (1 - mt)); fn = np.maximum(0, (mt - ph) / mt)
    gro = np.where(yt == 1, np.where(ph >= mt, ph / mt, 1.0), np.where(ph >= mt, 1.0, 1.0))  # placeholder
    gk = np.where(yt == 1, ph / mt, (1 - ph) / (1 - mt))
    gk = np.log2(gk)
    ident = np.abs(gk.mean() - (Lm - Lp))
    ev = te.event.astype(str).values
    idx = pd.Series(range(len(te))).groupby(ev).apply(list).tolist()
    rng = np.random.default_rng(0)
    bs = np.array([np.concatenate([gi[idx[i]] for i in rng.integers(0, len(idx), len(idx))]).mean() for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    yr = pd.to_datetime(d.close_ts, unit="s").dt
    print(f"=== {label} ===")
    print(f"N={n} (treino {k}, teste {len(te)}) | periodo {pd.to_datetime(d.close_ts.min(), unit='s').date()} a {pd.to_datetime(d.close_ts.max(), unit='s').date()}")
    print(f"eventos distintos: total {d.event.nunique()}, teste {len(idx)} (max mercados/evento {d.groupby('event').size().max()})")
    print(f"taxa de Yes: total {y.mean():.3f}, treino {tr.y.mean():.3f}, teste {te.y.mean():.3f}")
    print(f"preco nos extremos (<.1 ou >=.9): {ext:.1%} | contratos no meio (.1,.9): total {mid}, teste {((te.m>.1)&(te.m<.9)).sum()}, [.4,.6] teste {((te.m>=.4)&(te.m<=.6)).sum()}")
    print(f"alpha={lr.intercept_[0]:.3f} beta={lr.coef_[0][0]:.3f}")
    print(f"L_unif=1.0000 | L_mercado={Lm:.4f} | L_recal={Lp:.4f} | dL={Lm-Lp:+.5f} bit  IC95%(boot evento) [{lo:+.5f}, {hi:+.5f}]  zscore~{(Lm-Lp)/bs.std():.2f}")
    print(f"identidade |mean(g_i) - dL| = {ident:.2e}")
    # fracao com |f|>0 (quantos contratos teriam posicao)
    print(f"look-ahead: |close - fim_programado|>2d em {((d.close_ts - pd.to_numeric(d.sched_end_ts, errors='coerce')).abs() > 2*86400).mean():.1%}")
    return d


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p, p)
