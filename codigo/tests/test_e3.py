import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kc import e3, info


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    close = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 700, n)), unit="D")
    ev = rng.integers(0, 150, n).astype(str)              # eventos misturados no tempo (caso difícil)
    m = rng.uniform(.02, .98, n)
    p_true = np.clip(m + rng.normal(0, .05, n), .01, .99)
    y = (rng.random(n) < p_true).astype(int)
    return pd.DataFrame({"id": np.arange(n).astype(str), "event": ev, "question": "q", "close": close, "m": m, "y": y, "neg_risk": False})


def test_split_purge_synthetic():
    df = synthetic()
    tr, te, c = e3.split(df)
    assert set(tr.event).isdisjoint(set(te.event))
    assert tr.close.max() < te.close.min()
    assert c["n_train"] + c["n_test"] + c["n_purged"] == len(df)


def test_split_real_polymarket():
    df = e3.load_polymarket()
    tr, te, c = e3.split(df)
    assert c["events_in_both"] == 0 and c["train_max_close_before_t_star"] and c["test_min_close_ge_t_star"]
    assert len(df) == 3236 and 0.25 < c["test_share"] < 0.35


def test_identity_on_synthetic_and_real():
    out = e3.evaluate(synthetic(), eps=0.0005, full=False)
    assert out["identity_max_abs_err_per_contract"] < 1e-12
    out = e3.evaluate(e3.load_polymarket(), eps=0.0005, full=True)
    assert out["identity_abs_err"] < 1e-12 and out["identity_max_abs_err_per_contract"] < 1e-12
    # curva fracionária: lam=0 -> 0 ; lam=1 -> delta L (identidade exata em [0,1])
    c = out["lambda_curve"]; lam = np.array(c["lam"]); mean = np.array(c["mean"])
    assert abs(mean[lam == 0][0]) < 1e-12
    assert abs(mean[lam == 1][0] - out["delta_L"]) < 1e-12


def test_example_contract_rule():
    out = e3.evaluate(e3.load_polymarket(), eps=0.0005, full=False)
    te = out["_te"]
    ex = e3.example_contract(te)
    s = te[(te.m >= .4) & (te.m <= .6)]
    assert ex["question"] == s.iloc[0].question and ex["g_equals_Lm_minus_Lp"]
