"""E3: o dicionário em dados reais (Q4). Polymarket.

Procedimento congelado (ver plano): previsão do mercado = preço 24 h antes do fechamento, truncado em
[eps, 1-eps]; divisão cronológica 70/30 com eventos inteiros no teste; recalibração logística ajustada só
no treino; metrica principal Delta L = L_m - L_phat no teste, com bootstrap por evento.
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import info, style

ROOT = style.ROOT
POLY_CSV = os.path.join(ROOT, "dados", "polymarket_csv_estudo", "polymarket-resolved-markets-2023-2026.csv")
EPS = 0.0005
EPS_GRID = [0.0005, 0.001, 0.005, 0.01]
LAMS = np.round(np.arange(0, 2.0001, 0.05), 2)
BOOT = 2000
BOOT_SEED = 0


# ---------- dados ----------
def load_polymarket(path=POLY_CSV):
    d = pd.read_csv(path)
    return pd.DataFrame({"id": d.id.astype(str), "event": d.event.astype(str), "question": d.question,
                         "close": pd.to_datetime(d.close_date), "m": d.yes_price_24h.astype(float),
                         "y": d.outcome_yes.astype(int), "neg_risk": d.neg_risk.astype(bool)})


def split(df, frac=0.7):
    """Corte temporal com purga.

    t* = quantil 70% das datas de fechamento. Teste = mercados que fecham em ou depois de t*.
    Treino = mercados de eventos cujos mercados fecharam TODOS antes de t*. Mercados que fecharam antes de t*
    mas pertencem a um evento com algum fechamento em/depois de t* são descartados (purga), para que
    (i) nenhum evento fique nos dois lados e (ii) o treino nunca use informação posterior ao início do teste.
    """
    d = df.sort_values("close", kind="mergesort").reset_index(drop=True)
    t_star = d.close.iloc[int(frac * len(d))]
    ev_max = d.groupby("event").close.max()
    late_events = set(ev_max[ev_max >= t_star].index)
    te = d[d.close >= t_star].copy()
    tr = d[~d.event.isin(late_events)].copy()
    purged = len(d) - len(tr) - len(te)
    checks = {
        "t_star": str(t_star), "n_train": len(tr), "n_test": len(te), "n_purged": int(purged),
        "test_share": len(te) / len(d),
        "events_in_both": len(set(tr.event) & set(te.event)),
        "train_max_close_before_t_star": bool(tr.close.max() < t_star),
        "test_min_close_ge_t_star": bool(te.close.min() >= t_star),
        "events_train": int(tr.event.nunique()), "events_test": int(te.event.nunique()),
    }
    assert checks["events_in_both"] == 0 and checks["train_max_close_before_t_star"] and checks["test_min_close_ge_t_star"]
    return tr, te, checks


# ---------- modelo ----------
def prep(d, eps):
    d = d.copy()
    d["mc"] = d.m.clip(eps, 1 - eps)
    d["z"] = np.log(d.mc / (1 - d.mc))
    return d


def fit_recal(tr, eps):
    tr = prep(tr, eps)
    lr = LogisticRegression(C=1e6).fit(tr[["z"]].values, tr.y.values)
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def predict(d, alpha, beta, eps):
    z = np.log(d.mc / (1 - d.mc)).values
    return np.clip(1 / (1 + np.exp(-(alpha + beta * z))), eps, 1 - eps)


def boot_blocks(values_by_event, counts, B=BOOT, seed=BOOT_SEED):
    """Médias reamostrando eventos: values_by_event (E x K) soma por evento, counts (E,)."""
    rng = np.random.default_rng(seed)
    E = len(counts)
    idx = rng.integers(0, E, (B, E))
    num = values_by_event[idx].sum(axis=1)          # B x K
    den = counts[idx].sum(axis=1)[:, None]
    return num / den


def by_event(te, G):
    """Agrega G (N x K) por evento: retorna soma (E x K) e contagem (E,)."""
    codes, _ = pd.factorize(te.event)
    E = codes.max() + 1
    S = np.zeros((E, G.shape[1])); np.add.at(S, codes, G)
    c = np.bincount(codes, minlength=E).astype(float)
    return S, c


def evaluate(df, eps=EPS, lams=LAMS, full=True):
    tr, te, checks = split(df)
    alpha, beta = fit_recal(tr, eps)
    te = prep(te, eps).sort_values("close", kind="mergesort").reset_index(drop=True)
    m = te.mc.values; y = te.y.values
    ph = predict(te, alpha, beta, eps)
    Lm = info.logloss_bits(y, m); Lp = info.logloss_bits(y, ph)
    g = np.log2(info.growth_factor(y, ph, m))            # crescimento realizado pela fração de Kelly
    dL = float((Lm - Lp).mean())
    S, c = by_event(te, (Lm - Lp)[:, None])
    bs = boot_blocks(S, c)[:, 0]
    out = {"eps": eps, "alpha": alpha, "beta": beta, "n_test": len(te), "checks": checks,
           "L_uniform": 1.0, "L_market": float(Lm.mean()), "L_recal": float(Lp.mean()), "delta_L": dL,
           "delta_L_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "identity_abs_err": float(abs(g.mean() - dL)), "identity_max_abs_err_per_contract": float(np.max(np.abs(g - (Lm - Lp)))),
           "yes_rate_train": float(tr.y.mean()), "yes_rate_test": float(te.y.mean()),
           "n_mid_test_0.1_0.9": int(((te.m > .1) & (te.m < .9)).sum()),
           "n_mid_test_0.4_0.6": int(((te.m >= .4) & (te.m <= .6)).sum())}
    if full:
        G = np.column_stack([np.log2(info.growth_factor(y, np.clip(m + l * (ph - m), eps, 1 - eps), m)) for l in lams])
        S2, c2 = by_event(te, G)
        bl = boot_blocks(S2, c2, B=1000)
        out["lambda_curve"] = {"lam": lams.tolist(), "mean": G.mean(axis=0).tolist(),
                               "lo": np.percentile(bl, 2.5, axis=0).tolist(), "hi": np.percentile(bl, 97.5, axis=0).tolist(),
                               "note": "exata para lam em [0,1]; para lam>1 q_lambda truncado em [eps,1-eps]"}
    out["_te"] = te.assign(ph=ph, Lm=Lm, Lp=Lp, g=g)
    return out


# ---------- calibração e decomposição ----------
def calib_table(r, y, nb=10):
    edges = np.linspace(0, 1, nb + 1)
    b = np.clip(np.digitize(r, edges[1:-1]), 0, nb - 1)
    rows = []
    for k in range(nb):
        s = b == k
        if s.sum():
            rows.append({"bin": f"{edges[k]:.1f}-{edges[k+1]:.1f}", "n": int(s.sum()), "mean_pred": float(r[s].mean()), "freq_obs": float(y[s].mean())})
    return rows


def decompose(r, y, nb=10):
    """L_r ~ refinamento (entropia dentro das faixas) + calibração (KL freq_obs || pred_media)."""
    rows = calib_table(r, y, nb)
    n = len(y)
    ref = sum(x["n"] / n * float(info.h_bin(x["freq_obs"])) for x in rows)
    cal = sum(x["n"] / n * float(info.kl_bin(np.clip(x["freq_obs"], 1e-12, 1 - 1e-12), x["mean_pred"])) for x in rows)
    exact = float(info.logloss_bits(y, r).mean())
    return {"refinement": ref, "calibration": cal, "sum": ref + cal, "exact_logloss": exact}


# ---------- exemplo real ----------
def example_contract(te):
    """Primeiro contrato do teste (ordem de fechamento) com preço 24h entre 0,40 e 0,60 (regra prévia)."""
    s = te[(te.m >= 0.40) & (te.m <= 0.60)]
    row = s.iloc[0] if len(s) else te.iloc[0]
    fallback = not len(s)
    m, q, y = float(row.mc), float(row.ph), int(row.y)
    f, side = info.kelly_fraction(q, m)
    fac = float(info.growth_factor(y, q, m))
    steps = {
        "question": row.question, "close": str(row.close.date()), "fallback_first_of_test": fallback,
        "price_m": m, "model_q": q, "outcome_y": y, "kelly_fraction": float(f), "side": "YES" if side > 0 else ("NO" if side < 0 else "nenhum"),
        "L_market_bits": float(info.logloss_bits(y, m)), "L_recal_bits": float(info.logloss_bits(y, q)),
        "growth_factor": fac, "g_bits": float(np.log2(fac)),
        "g_equals_Lm_minus_Lp": abs(float(np.log2(fac)) - (float(info.logloss_bits(y, m)) - float(info.logloss_bits(y, q)))) < 1e-12,
    }
    return steps


# ---------- figuras ----------
def plot_calibration(res, name="fig3a_calibracao.png"):
    import matplotlib.pyplot as plt
    style.setup()
    te = res["_te"]
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.plot([0, 1], [0, 1], color="#c9c9c9", lw=5, solid_capstyle="round", zorder=1, label="calibração perfeita")
    for col, lab, c in (("mc", "mercado", style.C[0]), ("ph", "recalibrado", style.C[1])):
        t = [x for x in calib_table(te[col].values, te.y.values) if x["n"] >= 5]
        ax.plot([x["mean_pred"] for x in t], [x["freq_obs"] for x in t], "o-", color=c, ms=8, mec="white", mew=1.5, label=lab, lw=1.6)
        if col == "mc":
            for x in t:
                ax.annotate(f"n={x['n']}", (x["mean_pred"], x["freq_obs"]), xytext=(5, -11), textcoords="offset points", fontsize=7, color=style.INK2)
    ax.set_xlabel("probabilidade prevista (média da faixa)"); ax.set_ylabel("frequência observada de Yes")
    ax.set_title("Calibração no teste (faixas de 0,1; n ≥ 5)")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.legend(loc="upper left")
    return style.save_fig(fig, name)


def plot_compression(prim, sens, name="fig3b_compressao.png"):
    import matplotlib.pyplot as plt
    style.setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    labs = ["uniforme\n(0,5 sempre)", "mercado", "recalibrado"]
    vals = [1.0, prim["L_market"], prim["L_recal"]]
    a.barh(range(3), vals, color=[style.REF, style.C[0], style.C[1]], height=0.55)
    for i, v in enumerate(vals):
        a.text(v + 0.012, i, f"{v:.4f}", va="center", fontsize=9, color=style.INK)
    a.set_yticks(range(3)); a.set_yticklabels(labs); a.invert_yaxis(); a.set_xlim(0, 1.25)
    a.set_xlabel("comprimento ideal médio (bits por evento), teste"); a.set_title("Compressão dos resultados (Polymarket)")
    rows = [(f"Polymarket, ε={s['eps']:g}", s, style.C[0]) for s in sens]
    for i, (lab, s, c) in enumerate(rows):
        lo, hi = s["delta_L_ci95"]
        b.hlines(i, lo, hi, color=c, lw=2.5, capstyle="round")
        b.plot(s["delta_L"], i, "o", color=c, ms=8, mec="white", mew=1.5)
        b.text(hi + 0.0005, i, f"{s['delta_L']:+.4f}", va="center", fontsize=8, color=style.INK2)
    b.axvline(0, color=style.REF, lw=1)
    b.set_yticks(range(len(rows))); b.set_yticklabels([r[0] for r in rows], fontsize=8); b.invert_yaxis()
    b.set_xlabel(r"$\Delta L = L_m - L_{\hat p}$ (bits por evento) e IC 95% por bootstrap em eventos")
    b.set_title("Economia de bits do modelo recalibrado")
    return style.save_fig(fig, name)


def plot_kelly(prim, name="fig3c_kelly.png"):
    import matplotlib.pyplot as plt
    style.setup()
    te = prim["_te"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    x = np.arange(1, len(te) + 1)
    cg = np.cumsum(te.g.values); cb = np.cumsum((te.Lm - te.Lp).values)
    a.plot(x, cb, color="#c9c9c9", lw=6, solid_capstyle="round", label="bits economizados acumulados", zorder=1)
    a.plot(x, cg, color=style.C[0], lw=1.8, label=r"escore de crescimento de Kelly, $\sum g_i$")
    a.axhline(0, color=style.REF, lw=1)
    a.set_xlabel("contratos do teste, em ordem de fechamento"); a.set_ylabel("bits (acumulado)")
    a.set_title("Os dois acumulados coincidem (não é patrimônio real)")
    a.legend(loc="upper left")
    c = prim["lambda_curve"]; lam = np.array(c["lam"])
    b.fill_between(lam, np.array(c["lo"]) * 1e3, np.array(c["hi"]) * 1e3, color=style.C[0], alpha=0.18, lw=0)
    b.plot(lam, np.array(c["mean"]) * 1e3, color=style.C[0], lw=2)
    b.axhline(0, color=style.REF, lw=1); b.axvline(1, color=style.REF, lw=1, ls=":")
    b.axvspan(1, lam.max(), color="#f3f3f3", zorder=0)
    b.text(1.02, b.get_ylim()[0] + 0.05 * (b.get_ylim()[1] - b.get_ylim()[0]), "q truncado em [ε,1−ε]", fontsize=8, color=style.INK2)
    b.set_xlabel(r"fração do modelo aplicada, $\lambda$ ($q_\lambda=m+\lambda(\hat p-m)$)")
    b.set_ylabel("crescimento médio (milibits por evento)")
    b.set_title("Kelly fracionário nos dados reais (IC 95% por evento)")
    return style.save_fig(fig, name)


# ---------- execução ----------
def run():
    poly = load_polymarket()
    prim = evaluate(poly, EPS, full=True)
    sens = [evaluate(poly, e, full=False) if e != EPS else prim for e in EPS_GRID]
    te = prim["_te"]
    extra = {
        "calibration_market": calib_table(te.mc.values, te.y.values),
        "calibration_recal": calib_table(te.ph.values, te.y.values),
        "decomposition_market": decompose(te.mc.values, te.y.values),
        "decomposition_recal": decompose(te.ph.values, te.y.values),
        "example_contract": example_contract(te),
        "by_category": {},
    }
    for flag, lab in ((False, "avulso"), (True, "neg_risk")):
        s = te[te.neg_risk == flag] if "neg_risk" in te else te.iloc[0:0]
        if len(s) > 10:
            S_, c_ = by_event(s, (s.Lm - s.Lp).values[:, None])
            bs_ = boot_blocks(S_, c_)[:, 0]
            extra["by_category"][lab] = {"n": len(s), "n_events": int(s.event.nunique()), "L_market": float(s.Lm.mean()), "L_recal": float(s.Lp.mean()),
                                         "delta_L": float((s.Lm - s.Lp).mean()),
                                         "delta_L_ci95": [float(np.percentile(bs_, 2.5)), float(np.percentile(bs_, 97.5))]}
    files = [plot_calibration(prim), plot_compression(prim, sens), plot_kelly(prim)]
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    out = {"primary_polymarket": strip(prim), "sensitivity_eps": [strip(s) for s in sens], **extra}
    style.save_json(out, "e3_resultados.json")
    return out, files


if __name__ == "__main__":
    import json
    o, f = run()
    p = o["primary_polymarket"]
    print({k: p[k] for k in ("n_test", "alpha", "beta", "L_market", "L_recal", "delta_L", "delta_L_ci95", "identity_abs_err", "yes_rate_train", "yes_rate_test", "n_mid_test_0.1_0.9", "n_mid_test_0.4_0.6")})
    print(p["checks"])
    for s in o["sensitivity_eps"]:
        print("eps", s["eps"], round(s["delta_L"], 5), [round(v, 5) for v in s["delta_L_ci95"]])
    print(json.dumps(o["example_contract"], indent=1, ensure_ascii=False))
    print(o["decomposition_market"], o["decomposition_recal"])
    print(o["by_category"])
    print(f)
