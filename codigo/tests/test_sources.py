import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kc import sources, arith


def test_kt_closed_equals_sequential():
    rng = np.random.default_rng(0)
    for n in (1, 2, 10, 500, 3000):
        y = sources.simulate(.37, n, rng)
        q1 = sources.kt_probs(y)
        seq = -np.sum(np.where(y == 1, np.log2(q1), np.log2(1 - q1)))
        assert abs(seq - sources.kt_len_closed(y.sum(), n)) < 1e-9
        assert abs(seq - arith.ideal_length(y.tolist(), arith.kt_model)) < 1e-9


def test_oracle_matches_entropy_in_expectation():
    rng = np.random.default_rng(1)
    p, n = .7, 200000
    y = sources.simulate(p, n, rng)
    h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    assert abs(sources.oracle_len(y.sum(), n, p) / n - h) < 5e-3


def test_compressors_return_sizes():
    y = sources.simulate(.5, 4000, np.random.default_rng(2))
    s = sources.compress_sizes(y)
    assert set(s) == {f"{c}_{t}" for c in ("zlib", "bz2", "lzma") for t in ("emp", "sim")}
    assert all(v > 0 for v in s.values())
    # sequência aleatória a 50%: nenhum compressor pode ficar muito abaixo de n bits
    assert min(s.values()) > 0.9 * 4000
