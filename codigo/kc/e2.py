"""E2: custo de aprender a distribuição (Q3). KT, codificador aritmético real e compressores gerais."""
import time

import numpy as np

from . import arith, info, sources, style

PS = [0.5, 0.7, 0.9]
NS = [10, 100, 1000, 10000, 100000]
M_ODDS = 0.5                      # odds justas do apostador (retorno bruto 2 por unidade)
REPS_MODEL = {10: 2000, 100: 2000, 1000: 2000, 10000: 2000, 100000: 500}
REPS_REAL = {10: 50, 100: 50, 1000: 50, 10000: 20, 100000: 3}
SEED = 5


def model_based(rng):
    """Excesso KT - oráculo por forma fechada (vetorizado)."""
    rows = []
    for p in PS:
        for n in NS:
            R = REPS_MODEL[n]
            k = rng.binomial(n, p, R)
            ex = sources.kt_len_closed(k, n) - sources.oracle_len(k, n, p)
            row = {"p": p, "n": n, "reps": R, "excess_mean": float(ex.mean()), "excess_sd": float(ex.std(ddof=1)),
                   "excess_minus_half_log2n": float(ex.mean() - 0.5 * np.log2(n))}
            if p > M_ODDS:
                qh = (k + 0.5) / (n + 1)
                lam = (qh - M_ODDS) / (p - M_ODDS)
                row["P_lam_eff_gt_1"] = float((lam > 1).mean())
                row["P_lam_eff_gt_2"] = float((lam > 2).mean())
                row["P_lam_eff_lt_0"] = float((lam < 0).mean())
            rows.append(row)
    return rows


OVER_PS = [0.55, 0.6, 0.7]


def overbet_exact():
    """P(lambda_efetivo > t) e P(lado errado) exatas: lambda_ef = (q_hat - m)/(p - m), q_hat=(k+1/2)/(n+1), k~Bin(n,p)."""
    from scipy.stats import binom
    rows = []
    for p in OVER_PS:
        for n in NS:
            k = np.arange(n + 1)
            qh = (k + 0.5) / (n + 1)
            lam = (qh - M_ODDS) / (p - M_ODDS)
            pmf = binom.pmf(k, n, p)
            rows.append({"p": p, "n": n, "P_gt_1": float(pmf[lam > 1].sum()), "P_gt_1.5": float(pmf[lam > 1.5].sum()),
                         "P_gt_2": float(pmf[lam > 2].sum()), "P_wrong_side": float(pmf[lam < 0].sum())})
    return rows


def fit_slope(rows):
    out = {}
    for p in PS:
        r = [x for x in rows if x["p"] == p and x["n"] >= 100]
        x = np.log2([a["n"] for a in r]); y = np.array([a["excess_mean"] for a in r])
        slope, icpt = np.polyfit(x, y, 1)
        out[str(p)] = {"slope_per_log2n": float(slope), "intercept": float(icpt),
                       "c_mean_excess_minus_half_log2n": float(np.mean([a["excess_minus_half_log2n"] for a in r]))}
    return out


def real_coders(rng, verbose=False):
    """Codificador aritmético real + compressores gerais + identidade capital x código, em subamostra."""
    rows, ident_err, scatter = [], 0.0, []
    for p in PS:
        for n in NS:
            acc = {}
            ok = 0
            for r in range(REPS_REAL[n]):
                y = sources.simulate(p, n, rng)
                yl = y.tolist()
                t0 = time.time()
                bits = arith.encode(yl, arith.kt_model)
                dec_ok = arith.decode(bits, n, arith.kt_model) == yl
                ok += int(dec_ok)
                Lkt = float(sources.kt_len_closed(y.sum(), n))
                Lp = float(sources.oracle_len(y.sum(), n, p))
                bits_p = arith.encode(yl, arith.fixed_model(p))
                rec = {"arith_kt": len(bits), "arith_p": len(bits_p), "L_kt": Lkt, "L_p": Lp, "n_h": n * float(info.h_bin(p))}
                rec.update(sources.compress_sizes(y))
                for k_, v in rec.items():
                    acc.setdefault(k_, []).append(v)
                # identidade capital x código (apostador adaptativo, odds justas M_ODDS)
                q = sources.kt_probs(y)
                mm = np.where(y == 1, M_ODDS, 1 - M_ODDS)
                a = np.where(y == 1, q, 1 - q)
                logW = float(np.sum(np.log2(a / mm)))                 # riqueza adaptativa, soma de log-fatores
                logWstar = float(np.sum(np.log2(np.where(y == 1, p, 1 - p) / mm)))   # oráculo
                Lm = float(np.sum(-np.log2(mm)))
                ident_err = max(ident_err, abs(logW - (Lm - Lkt)), abs((logWstar - logW) - (Lkt - Lp)))
                if n in (100, 1000) and r < 25:
                    scatter.append({"p": p, "n": n, "code_excess": Lkt - Lp, "wealth_loss": logWstar - logW})
            row = {"p": p, "n": n, "reps": REPS_REAL[n], "roundtrip_ok": ok}
            for k_, v in acc.items():
                row[k_ + "_mean"] = float(np.mean(v))
            row["arith_kt_minus_L_kt_mean"] = float(np.mean(np.array(acc["arith_kt"]) - np.array(acc["L_kt"])))
            row["arith_kt_minus_L_kt_max"] = float(np.max(np.array(acc["arith_kt"]) - np.array(acc["L_kt"])))
            rows.append(row)
            if verbose:
                print("real", p, n, row["roundtrip_ok"], flush=True)
    return rows, ident_err, scatter


def compute(verbose=False):
    rng = np.random.default_rng(SEED)
    mb = model_based(rng)
    fit = fit_slope(mb)
    ob = overbet_exact()
    real, ident_err, scatter = real_coders(rng, verbose)
    return {"model_based": mb, "fit": fit, "overbet_exact": ob, "real": real, "identity_max_abs_err_bits": ident_err,
            "setup": {"ps": PS, "ns": NS, "m_odds": M_ODDS, "reps_model": REPS_MODEL, "reps_real": REPS_REAL, "seed": SEED},
            "_scatter": scatter}


def plot(res):
    import matplotlib.pyplot as plt
    style.setup()
    mb, real = res["model_based"], res["real"]
    # Figura 2: excesso x n; bits/símbolo acima da entropia por método (p=0,7)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.7))
    nn = np.logspace(1, 5, 100)
    cs = np.mean([f["c_mean_excess_minus_half_log2n"] for f in res["fit"].values()])
    a.plot(nn, 0.5 * np.log2(nn) + cs, color="#c9c9c9", lw=6, solid_capstyle="round", label=f"½ log₂ n {cs:+.2f}", zorder=1)
    for i, p in enumerate(PS):
        r = [x for x in mb if x["p"] == p]
        a.plot([x["n"] for x in r], [x["excess_mean"] for x in r], "o-", color=style.C[i], ms=7, mec="white", mew=1.5, label=f"p={p}")
    a.set_xscale("log"); a.set_xlabel("n (número de símbolos)")
    a.set_ylabel(r"excesso médio $L_{KT}-L_p$ (bits)")
    a.set_title("Custo de aprender p: ½ log₂ n, independente de p")
    a.legend(loc="upper left")
    p = 0.7
    r = [x for x in real if x["p"] == p]
    ns = [x["n"] for x in r]
    series = [("arith_kt_mean", "aritmético + KT", style.C[0]), ("zlib_sim_mean", "zlib (1 byte/símbolo)", style.C[1]),
              ("bz2_sim_mean", "bz2 (1 byte/símbolo)", style.C[2]), ("lzma_sim_mean", "lzma (1 byte/símbolo)", style.C[3])]
    for key, lab, col in series:
        y = [(x[key] - x["L_p_mean"]) / x["n"] for x in r]
        b.plot(ns, y, "o-", color=col, ms=7, mec="white", mew=1.5, label=lab)
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xlabel("n (número de símbolos)")
    b.set_ylabel("bits por símbolo acima do código oráculo")
    b.set_title("Tamanhos reais (p=0,7): aritmético × compressores gerais")
    b.legend(loc="upper right", fontsize=8)
    f2 = style.save_fig(fig, "fig2_custo_de_aprender.png")
    # Figura 2b: identidade capital x código e superaposta
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    sc = res["_scatter"]
    x = np.array([s["code_excess"] for s in sc]); y = np.array([s["wealth_loss"] for s in sc])
    lim = [min(x.min(), y.min()) - 0.5, max(x.max(), y.max()) + 0.5]
    a.plot(lim, lim, color="#c9c9c9", lw=6, solid_capstyle="round", zorder=1)
    a.plot(x, y, "o", color=style.C[0], ms=5, mec="white", mew=0.8, alpha=0.9)
    a.set_xlabel(r"excesso de código $L_{KT}-L_p$ (bits)"); a.set_ylabel(r"perda de log-capital $\log_2W^*-\log_2W$ (bits)")
    a.set_title("Excesso de código = perda de capital")
    a.text(0.04, 0.95, f"erro máx. {res['identity_max_abs_err_bits']:.0e} bit", transform=a.transAxes, fontsize=8, color=style.INK2, va="top")
    a.set_aspect("equal", adjustable="box")
    ob = res["overbet_exact"]
    for i, pp in enumerate(OVER_PS):
        rr = [t for t in ob if t["p"] == pp]
        b.plot([t["n"] for t in rr], [100 * t["P_gt_2"] for t in rr], "o-", color=style.C[i], ms=7, mec="white", mew=1.5, label=f"p={pp}")
    b.set_xscale("log"); b.set_yscale("log"); b.set_ylim(1e-3, 100)
    b.set_xlabel("n (observações usadas para estimar p)"); b.set_ylabel("probabilidade (%), cálculo exato")
    b.set_title("Chance de λ efetivo > 2 (crescimento negativo)")
    b.legend(loc="upper right")
    f2b = style.save_fig(fig, "fig2b_identidade_e_superaposta.png")
    return [f2, f2b]


def run(verbose=False):
    res = compute(verbose)
    files = plot(res)
    clean = {k: v for k, v in res.items() if not k.startswith("_")}
    style.save_json(clean, "e2_resultados.json")
    return clean, files


if __name__ == "__main__":
    import json
    r, f = run(verbose=True)
    print(json.dumps(r["fit"], indent=1))
    print("identidade", r["identity_max_abs_err_bits"])
    for x in r["real"]:
        print(x["p"], x["n"], x["roundtrip_ok"], "/", x["reps"], "arith_kt-L_kt max", round(x["arith_kt_minus_L_kt_max"], 3),
              "arith", round(x["arith_kt_mean"], 1), "zlib_sim", round(x["zlib_sim_mean"], 1), "bz2_sim", round(x["bz2_sim_mean"], 1), "lzma_sim", round(x["lzma_sim_mean"], 1), "n_h", round(x["n_h_mean"], 1))
    print(f)
