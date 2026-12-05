import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kc import arith


def roundtrip(ys, model):
    bits = arith.encode(ys, model)
    assert arith.decode(bits, len(ys), model) == list(ys)
    return len(bits)


def test_edge_cases():
    for ys in ([], [0], [1], [0] * 500, [1] * 500, [0, 1] * 250):
        for model in (arith.kt_model, arith.fixed_model(.5), arith.fixed_model(.01), arith.fixed_model(.99)):
            roundtrip(ys, model)


def test_roundtrip_random_and_size():
    rng = np.random.default_rng(0)
    worst = -1e9
    for i in range(200):
        n = int(rng.choice([1, 2, 10, 100, 1000, 5000]))
        p = float(rng.choice([.01, .1, .5, .9, .99]))
        ys = (rng.random(n) < p).astype(int).tolist()
        for model in (arith.kt_model, arith.fixed_model(p)):
            size = roundtrip(ys, model)
            L = arith.ideal_length(ys, model)
            assert size >= L - 1e-6 - 1          # nunca abaixo do ideal (a menos de arredondamento)
            worst = max(worst, size - L)
    assert worst <= 2.5, worst                    # no máximo ~2 bits acima do ideal (+ quantização)


def test_kt_matches_closed_form():
    from scipy.special import gammaln
    rng = np.random.default_rng(1)
    ys = (rng.random(777) < .3).astype(int).tolist()
    k, n = sum(ys), len(ys)
    closed = -(gammaln(k + .5) + gammaln(n - k + .5) - 2 * gammaln(.5) - gammaln(n + 1)) / np.log(2)
    assert abs(arith.ideal_length(ys, arith.kt_model) - closed) < 1e-9
    assert abs(len(arith.encode(ys, arith.kt_model)) - closed) <= 2.5


def test_rare_symbol_with_extreme_model():
    # símbolo raro sob modelo muito concentrado: round-trip ainda correto
    ys = [0] * 3000 + [1] + [0] * 3000
    roundtrip(ys, arith.fixed_model(1e-5))
