"""Quantidades de teoria da informação e de Kelly (tudo em bits, log base 2).

Convenção: contrato YES com preço m em (0,1) paga 1 se y=1; NO custa 1-m e paga 1 se y=0.
Um apostador com crença q aplica Kelly: fração YES (q-m)/(1-m) se q>m; fração NO (m-q)/m se q<m.
"""
import numpy as np


def _xlog2(x, y):
    """x*log2(y) com a convenção 0*log(.)=0."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(x == 0, 0.0, x * np.log2(y))
    return out


def entropy(p):
    """Entropia de Shannon (bits) de um vetor de probabilidades."""
    p = np.asarray(p, float)
    return float(-np.sum(_xlog2(p, p)))


def h_bin(p):
    """Entropia binária (bits)."""
    p = np.asarray(p, float)
    return -(_xlog2(p, p) + _xlog2(1 - p, 1 - p))


def kl(p, q):
    """D_KL(p||q) em bits para vetores de probabilidade (mesmo tamanho)."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    return float(np.sum(_xlog2(p, p) - _xlog2(p, q)))


def kl_bin(p, q):
    """D_KL entre Bernoullis (bits); aceita arrays (broadcast)."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    return _xlog2(p, p / q) + _xlog2(1 - p, (1 - p) / (1 - q))


def logloss_bits(y, r):
    """Comprimento ideal (bits) de cada resultado y em {0,1} sob o modelo r=P(y=1)."""
    y = np.asarray(y, float)
    r = np.asarray(r, float)
    return -(y * np.log2(r) + (1 - y) * np.log2(1 - r))


def kelly_fraction(q, m):
    """Fração do patrimônio (YES se q>m, NO se q<m) e o lado: retorna (f, lado) com lado em {+1,-1,0}."""
    q = np.asarray(q, float)
    m = np.asarray(m, float)
    fy = np.maximum(0.0, (q - m) / (1 - m))
    fn = np.maximum(0.0, (m - q) / m)
    side = np.sign(q - m)
    return np.where(q >= m, fy, fn), side


def growth_factor(y, q, m):
    """Fator de crescimento do patrimônio após um contrato com preço m, apostando Kelly com crença q.

    y=1: q/m ; y=0: (1-q)/(1-m) (vale para YES, NO e posição nula).
    Calculado explicitamente a partir da posição para validar a álgebra (não usa a fórmula fechada).
    """
    y = np.asarray(y)
    q = np.asarray(q, float)
    m = np.asarray(m, float)
    f, side = kelly_fraction(q, m)
    yes_win = 1 - f + f / m          # compra YES: f/m contratos, cada um paga 1 se y=1
    yes_lose = 1 - f
    no_win = 1 - f + f / (1 - m)     # compra NO: f/(1-m) contratos, pagam 1 se y=0
    no_lose = 1 - f
    yes = np.where(y == 1, yes_win, yes_lose)
    no = np.where(y == 0, no_win, no_lose)
    return np.where(side >= 0, yes, no)


def q_lambda(p, m, lam):
    """Crença equivalente a apostar a fração lam do Kelly verdadeiro."""
    return m + lam * (p - m)


def G_direct(p, m, lam):
    """Crescimento esperado (bits/rodada) ao apostar lam*f* (caso p>m, contrato YES), pela definição."""
    f = lam * (p - m) / (1 - m)
    return p * np.log2(1 + f * (1 - m) / m) + (1 - p) * np.log2(1 - f)


def G_kl(p, m, lam):
    """Mesmo crescimento pela identidade D(p||m) - D(p||q_lambda)."""
    return kl_bin(p, m) - kl_bin(p, q_lambda(p, m, lam))


def G_approx(p, m, lam):
    """Aproximação de segunda ordem (conjectura C2): D(p||m)*lam*(2-lam)."""
    return kl_bin(p, m) * lam * (2 - lam)
