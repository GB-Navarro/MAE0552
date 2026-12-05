"""Reexecuta tudo do zero: testes -> notebooks (que rodam E1, E2, E3) -> confere que as saídas existem.

Uso: python rodar_tudo.py
Todas as sementes são fixas; duas execuções devem gerar JSON idênticos.
"""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
ESPERADOS = [
    "resultados/e1_resultados.json", "resultados/e2_resultados.json", "resultados/e3_resultados.json",
    "figuras/fig1_kelly_fracionario.png", "figuras/fig1b_bits_desperdicados.png",
    "figuras/fig2_custo_de_aprender.png", "figuras/fig2b_identidade_e_superaposta.png",
    "figuras/fig3a_calibracao.png", "figuras/fig3b_compressao.png", "figuras/fig3c_kelly.png",
    "notebooks/01_kelly_vs_modelo.ipynb", "notebooks/02_custo_de_aprender.ipynb", "notebooks/03_mercado_real.ipynb",
]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def main():
    r = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "tests", "-q"], cwd=HERE)
    if r.returncode != 0:
        sys.exit("testes falharam")
    r = subprocess.run([sys.executable, "-X", "utf8", "build_notebooks.py"], cwd=HERE)
    if r.returncode != 0:
        sys.exit("falha ao gerar notebooks")
    faltando = [p for p in ESPERADOS if not os.path.exists(os.path.join(ROOT, p))]
    if faltando:
        sys.exit(f"faltam saídas: {faltando}")
    for p in ESPERADOS[:3]:
        print(p, sha(os.path.join(ROOT, p)))
    print("OK")


if __name__ == "__main__":
    main()
