import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kc import info


def test_entropy_example():
    assert abs(info.entropy([.5, .25, .125, .125]) - 1.75) < 1e-12


def test_kl_nonneg_and_zero():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = rng.dirichlet(np.ones(5)); q = rng.dirichlet(np.ones(5))
        assert info.kl(p, q) >= -1e-12
        assert abs(info.kl(p, p)) < 1e-12


def test_cross_entropy_decomposition():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(6)); q = rng.dirichlet(np.ones(6))
    H_pq = -np.sum(p * np.log2(q))
    assert abs(H_pq - (info.entropy(p) + info.kl(p, q))) < 1e-12


def test_identity_wealth_equals_codelength_difference():
    rng = np.random.default_rng(2)
    n = 5000
    m = rng.uniform(.05, .95, n); q = np.clip(m + rng.normal(0, .1, n), .01, .99)
    y = (rng.random(n) < q).astype(int)
    g = np.log2(info.growth_factor(y, q, m))
    Lm = info.logloss_bits(y, m); Lq = info.logloss_bits(y, q)
    assert np.max(np.abs(g - (Lm - Lq))) < 1e-12          # por contrato, não só na média


def test_growth_identity_kl():
    mx = 0
    for m, p in [(.5, .6), (.6, .7), (.2, .3), (.9, .95), (.01, .02), (.5, .52)]:
        fs = (p - m) / (1 - m)
        for lam in np.linspace(0, min(2.5, .999 / fs), 60):
            mx = max(mx, abs(info.G_direct(p, m, lam) - info.G_kl(p, m, lam)))
    assert mx < 1e-12


def test_kelly_fraction_and_b1():
    # b=1 (m=.5): f* = 2p-1
    for p in (.55, .6, .8):
        f, side = info.kelly_fraction(p, .5)
        assert abs(f - (2 * p - 1)) < 1e-12 and side == 1
    # exemplo do plano: m=.6, q=.7 -> 25% no YES
    f, side = info.kelly_fraction(.7, .6)
    assert abs(f - .25) < 1e-12
    # sem vantagem -> sem posição
    f, side = info.kelly_fraction(.6, .6)
    assert f == 0 and side == 0


def test_growth_factors_yes_no():
    # YES: q=.7, m=.6 -> y=1: .7/.6 ; y=0: .3/.4
    assert abs(info.growth_factor(1, .7, .6) - .7 / .6) < 1e-12
    assert abs(info.growth_factor(0, .7, .6) - .3 / .4) < 1e-12
    # NO: q=.4, m=.6 -> y=0: .6/.4*... = (1-q)/(1-m)=.6/.4 ; y=1: q/m=.4/.6
    assert abs(info.growth_factor(0, .4, .6) - .6 / .4) < 1e-12
    assert abs(info.growth_factor(1, .4, .6) - .4 / .6) < 1e-12
    assert info.growth_factor(1, .6, .6) == 1.0


def test_kelly_optimum_is_max():
    p, m = .7, .6
    lam = np.linspace(0, 1.9, 1901)
    g = info.G_direct(p, m, lam)
    assert abs(lam[np.argmax(g)] - 1.0) < 2e-3
