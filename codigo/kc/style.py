"""Estilo gráfico (paleta de referência da skill dataviz, modo claro) e utilitários de saída."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# categóricos em ordem fixa (slots 1..5), cinzas para referência
C = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
REF = "#8a8a8a"

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG_DIR = os.path.join(ROOT, "figuras")
RES_DIR = os.path.join(ROOT, "resultados")


def setup():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 9,
        "figure.dpi": 100, "savefig.dpi": 150,
    })


def save_fig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_json(obj, name):
    os.makedirs(RES_DIR, exist_ok=True)
    path = os.path.join(RES_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)
    return path
