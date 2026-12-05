"""E1: modelo errado x aposta errada (Q2). Kelly fracionário = encolhimento do modelo."""
import numpy as np
from scipy.optimize import brentq

from . import info, style

PAIRS = [(0.5, 0.52), (0.5, 0.6), (0.6, 0.7), (0.2, 0.3), (0.9, 0.95)]   # (m, p), p > m
MC_PAIR = (0.6, 0.7)
MC_LAMS = [0.25, 0.5, 1.0, 1.5, 2.0]
SEED = 11


def compute(n_paths=5000, n_bets=1000):
    out = {"pairs": {}, "mc": {}}
    for (m, p) in PAIRS:
        fs = (p - m) / (1 - m)
        lam_max = min(2.5, 0.999 / fs)
        lam = np.linspace(0, lam_max, 400)
        Gd, Gk, Ga = info.G_direct(p, m, lam), info.G_kl(p, m, lam), info.G_approx(p, m, lam)
        D = float(info.kl_bin(p, m))
        rel = Gd / D
        # raiz de G=0 além de lambda=1 (se existir antes de f=1) e pontos de metade do máximo
        zero = None
        if info.G_direct(p, m, lam_max) < 0:
            zero = float(brentq(lambda l: info.G_direct(p, m, l), 1.0001, lam_max))
        half_lo = float(brentq(lambda l: info.G_direct(p, m, l) - D / 2, 1e-6, 1.0))
        half_hi = None
        if info.G_direct(p, m, lam_max) < D / 2:
            half_hi = float(brentq(lambda l: info.G_direct(p, m, l) - D / 2, 1.0, lam_max))
        grid = lam[lam <= 1.5]
        out["pairs"][f"m={m},p={p}"] = {
            "m": m, "p": p, "f_star": fs, "D_KL_bits": D, "lam_max_f<1": lam_max,
            "max_abs_err_direct_vs_KL": float(np.max(np.abs(Gd - Gk))),
            "G_over_D_at_0.5": float(info.G_direct(p, m, 0.5) / D),
            "G_over_D_at_1.5": float(info.G_direct(p, m, 1.5) / D) if 1.5 <= lam_max else None,
            "max_abs_dev_from_parabola_lam<=1.5": float(np.max(np.abs(info.G_direct(p, m, grid) / D - grid * (2 - grid)))),
            "lam_zero_exact": zero, "lam_half_low": half_lo, "lam_half_high": half_hi,
            "approx_lam_zero": 2.0, "approx_lam_half": [1 - np.sqrt(.5), 1 + np.sqrt(.5)],
            "_curve": {"lam": lam, "rel": rel, "approx": Ga / D},
        }
    # Monte Carlo no par MC_PAIR
    m, p = MC_PAIR
    fs = (p - m) / (1 - m)
    rng = np.random.default_rng(SEED)
    y = rng.random((n_paths, n_bets)) < p
    for lam in MC_LAMS:
        f = lam * fs
        if f >= 1:
            out["mc"][str(lam)] = {"ruin_on_first_loss": True}
            continue
        step = np.where(y, np.log2(1 + f * (1 - m) / m), np.log2(1 - f))
        path = np.cumsum(step, axis=1)
        runmax = np.maximum.accumulate(np.concatenate([np.zeros((n_paths, 1)), path], axis=1), axis=1)[:, 1:]
        dd = 1 - 2.0 ** (-(runmax - path).max(axis=1))
        final = path[:, -1]
        out["mc"][str(lam)] = {
            "mean_logW_per_bet": float(final.mean() / n_bets),
            "theory_G": float(info.G_direct(p, m, lam)),
            "frac_final_below_start": float((final < 0).mean()),
            "median_max_drawdown": float(np.median(dd)),
            "q05": float(np.percentile(final, 5)), "q50": float(np.percentile(final, 50)), "q95": float(np.percentile(final, 95)),
        }
    out["mc_setup"] = {"pair": {"m": m, "p": p}, "n_paths": n_paths, "n_bets": n_bets, "seed": SEED}
    return out


def plot(res):
    import matplotlib.pyplot as plt
    style.setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    # painel esquerdo: G/D exato por par e parábola
    lam_ref = np.linspace(0, 2.2, 200)
    a.plot(lam_ref, lam_ref * (2 - lam_ref), color="#c9c9c9", lw=6, solid_capstyle="round", label=r"aproximação $\lambda(2-\lambda)$", zorder=1)
    for i, (k, v) in enumerate(res["pairs"].items()):
        c = v["_curve"]
        a.plot(c["lam"], c["rel"], color=style.C[i], label=f"m={v['m']}, p={v['p']}")
    a.axhline(0, color=style.REF, lw=1)
    a.axvline(1, color=style.REF, lw=1, ls=":")
    a.set_ylim(-1.3, 1.1)
    a.set_xlim(0, 2.55)
    a.set_xlabel(r"fração do Kelly verdadeiro, $\lambda$ (1 = Kelly pleno)")
    a.set_ylabel(r"crescimento relativo $G(\lambda)/D_{KL}(p\|m)$")
    a.set_title("Crescimento por fração apostada: exato × aproximação de 2ª ordem")
    a.legend(loc="lower left", fontsize=8)
    # painel direito: distribuição de log2 W_n por lambda (par MC)
    m, p = MC_PAIR
    xs, labels = [], []
    for j, lam in enumerate(MC_LAMS):
        r = res["mc"][str(lam)]
        if r.get("ruin_on_first_loss"):
            continue
        b.vlines(j, r["q05"], r["q95"], color=style.C[0], lw=2.5, capstyle="round")
        b.plot(j, r["q50"], "o", color=style.C[0], ms=7, mec="white", mew=1.5)
        b.text(j, r["q95"] + 6, f"{100*r['frac_final_below_start']:.0f}% abaixo\ndo inicial", ha="center", va="bottom", fontsize=8, color=style.INK2)
        xs.append(j); labels.append(f"{lam:g}")
    b.axhline(0, color=style.REF, lw=1)
    b.set_xticks(xs); b.set_xticklabels(labels)
    b.set_xlim(-0.6, len(MC_LAMS) - 0.4)
    b.set_xlabel(r"$\lambda$")
    b.set_ylabel(r"$\log_2 W_{1000}$ (5%–95% e mediana)")
    b.set_title(f"Trajetórias simuladas (m={m}, p={p}, 5 000 trajetórias)")
    b.set_ylim(top=b.get_ylim()[1] + 25)
    return style.save_fig(fig, "fig1_kelly_fracionario.png")


def plot_waste(res_unused=None):
    import matplotlib.pyplot as plt
    style.setup()
    m, p = 0.5, 0.6
    q = np.linspace(0.5, 0.7, 300)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot((q - p) * 100, info.kl_bin(p, q), color=style.C[0], label=r"$D_{KL}(p\|q)$ exato")
    ax.plot((q - p) * 100, (q - p) ** 2 / (2 * p * (1 - p) * np.log(2)), color=style.REF, ls="--", label="aproximação quadrática")
    for lam in (0, 0.5, 1.5, 2):
        ql = info.q_lambda(p, m, lam)
        ax.plot((ql - p) * 100, info.kl_bin(p, ql), "o", color=style.C[1], ms=7, mec="white", mew=1.5)
        ax.annotate(f"λ={lam:g}", ((ql - p) * 100, info.kl_bin(p, ql)), xytext=(6, 6), textcoords="offset points", fontsize=8, color=style.INK2)
    ax.set_xlabel(r"erro de probabilidade $q-p$ (pontos percentuais), com $p=0{,}6$, $m=0{,}5$")
    ax.set_ylabel("bits desperdiçados por evento")
    ax.set_title("Modelo errado = aposta errada: mesma curva em $q_\\lambda$")
    ax.legend(loc="upper center")
    return style.save_fig(fig, "fig1b_bits_desperdicados.png")


def run(n_paths=5000, n_bets=1000):
    res = compute(n_paths, n_bets)
    f1 = plot(res)
    f2 = plot_waste()
    clean = {"pairs": {k: {kk: vv for kk, vv in v.items() if kk != "_curve"} for k, v in res["pairs"].items()},
             "mc": res["mc"], "mc_setup": res["mc_setup"]}
    style.save_json(clean, "e1_resultados.json")
    return clean, [f1, f2]


if __name__ == "__main__":
    r, f = run()
    import json
    print(json.dumps(r, indent=1, default=float)[:3000])
    print(f)
