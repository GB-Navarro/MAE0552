"""Codificador aritmético binário (Witten-Neal-Cleary) com inteiros Python.

Registradores de 64 bits, probabilidades quantizadas em 32 bits. O modelo é uma função
model(t, k) -> P(y_t = 1 | passado), onde t é o índice (0-based) e k o número de 1s já vistos.
O tamanho do código é ~ -sum log2 P(y_t) + (até 2 bits).
"""

PREC = 64
TOP = 1 << PREC
HALF = 1 << (PREC - 1)
QUARTER = 1 << (PREC - 2)
PB = 32
PTOT = 1 << PB


def _c1(p1):
    """Contagem inteira (em 1/2^32) associada ao símbolo 1, em [1, 2^32-1]."""
    c = int(round(p1 * PTOT))
    return min(max(c, 1), PTOT - 1)


def _split(low, high, c1):
    rng = high - low + 1
    c0 = PTOT - c1
    return low + ((rng * c0) >> PB)


def kt_model(t, k):
    """Estimador de Krichevsky-Trofimov: P(y_t=1) = (k+1/2)/(t+1)."""
    return (k + 0.5) / (t + 1)


def fixed_model(p):
    def model(t, k):
        return p
    return model


def encode(ys, model):
    """Codifica a sequência binária ys. Retorna a lista de bits do código."""
    low, high, pending = 0, TOP - 1, 0
    out = []

    def emit(b):
        nonlocal pending
        out.append(b)
        if pending:
            out.extend([1 - b] * pending)
            pending = 0

    k = 0
    for t, y in enumerate(ys):
        c1 = _c1(model(t, k))
        s = _split(low, high, c1)
        if y == 0:
            high = s - 1
        else:
            low = s
            k += 1
        while True:
            if high < HALF:
                emit(0)
            elif low >= HALF:
                emit(1)
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                pending += 1
                low -= QUARTER
                high -= QUARTER
            else:
                break
            low <<= 1
            high = (high << 1) | 1
    pending += 1
    emit(0 if low < QUARTER else 1)
    return out


def decode(bits, n, model):
    """Decodifica n símbolos a partir da lista de bits (bits além do fim contam como 0)."""
    it = iter(bits)

    def nxt():
        return next(it, 0)

    value = 0
    for _ in range(PREC):
        value = (value << 1) | nxt()
    low, high = 0, TOP - 1
    ys, k = [], 0
    for t in range(n):
        c1 = _c1(model(t, k))
        s = _split(low, high, c1)
        if value < s:
            y = 0
            high = s - 1
        else:
            y = 1
            low = s
            k += 1
        ys.append(y)
        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                low -= HALF
                high -= HALF
                value -= HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                low -= QUARTER
                high -= QUARTER
                value -= QUARTER
            else:
                break
            low <<= 1
            high = (high << 1) | 1
            value = (value << 1) | nxt()
    return ys


def ideal_length(ys, model):
    """Comprimento ideal sem quantização: -sum log2 P(y_t) sob o modelo (bits)."""
    import math
    L, k = 0.0, 0
    for t, y in enumerate(ys):
        p1 = model(t, k)
        L -= math.log2(p1 if y else 1 - p1)
        k += y
    return L
