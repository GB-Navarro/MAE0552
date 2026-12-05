"""Fontes de Bernoulli, comprimentos de código (KT e oráculo) e compressores de propósito geral."""
import bz2
import gc
import lzma
import time
import zlib

import numpy as np
from scipy.special import gammaln

LN2 = np.log(2.0)


def simulate(p, n, rng):
    return (rng.random(n) < p).astype(np.uint8)


def kt_len_closed(k, n):
    """Comprimento KT (bits) de uma sequência com k uns em n: -log2 [G(k+1/2)G(n-k+1/2)/(pi n!)]."""
    k = np.asarray(k, float)
    return -(gammaln(k + 0.5) + gammaln(n - k + 0.5) - 2 * gammaln(0.5) - gammaln(n + 1)) / LN2


def oracle_len(k, n, p):
    """Comprimento (bits) sob o modelo verdadeiro p."""
    k = np.asarray(k, float)
    return -(k * np.log2(p) + (n - k) * np.log2(1 - p))


def kt_probs(y):
    """P(y_t=1 | passado) sequencial do KT, vetorizado: (k_t + 1/2)/(t+1)."""
    y = np.asarray(y, int)
    k_before = np.concatenate([[0], np.cumsum(y)[:-1]])
    t = np.arange(len(y))
    return (k_before + 0.5) / (t + 1)


def _retry(fn, tries=6):
    """Repete em caso de MemoryError transitório (pressão de memória virtual no Windows)."""
    for i in range(tries):
        try:
            return fn()
        except MemoryError:
            gc.collect()
            time.sleep(1.0 + i)
    return fn()


def compress_sizes(y):
    """Tamanhos (bits) com compressores gerais, para a sequência y (array de 0/1).

    'emp' = bits empacotados 8 por byte; 'sim' = um byte por símbolo.
    """
    y = np.asarray(y, np.uint8)
    packed = np.packbits(y).tobytes()
    perbyte = y.tobytes()
    out = {}
    for tag, data in (("emp", packed), ("sim", perbyte)):
        out[f"zlib_{tag}"] = 8 * len(_retry(lambda: zlib.compress(data, 9)))
        out[f"bz2_{tag}"] = 8 * len(_retry(lambda: bz2.compress(data, 9)))
        out[f"lzma_{tag}"] = 8 * len(_retry(lambda: lzma.compress(data, preset=6)))
    return out
