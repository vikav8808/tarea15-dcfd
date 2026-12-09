"""Esquema explicativo de la reconstruccion MUSCL (figura 1 del informe).

No es un resultado del solver: los valores estan puestos a mano para ilustrar
como se obtienen W^L y W^R en una cara a partir de los valores medios.

Uso:  python tools/esquema_muscl.py [salida.png]
Por defecto escribe results/esquema_muscl.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def dibujar(salida):
    plt.rcParams.update({"font.size": 12, "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    W = [1.0, 2.0, 3.2]      # valores medios en las celdas i-1, i, i+1
    s = [0.7, 1.1, 0.48]     # pendientes limitadas (ilustrativas)
    gris, mor, cor = "#888780", "#534AB7", "#D85A30"
    for k in range(4):
        ax.axvline(k, color=cor if k == 2 else "#B4B2A9", ls=(0, (4, 4)), lw=1, zorder=1)
    for k in range(3):
        ax.plot([k, k + 1], [W[k], W[k]], color=gris, lw=2.2, zorder=2)
        ax.plot([k, k + 1], [W[k] - s[k] / 2, W[k] + s[k] / 2], color=mor, lw=2.2, zorder=3)
    WL, WR = W[1] + s[1] / 2, W[2] - s[2] / 2
    ax.plot(2, WL, "o", color=mor, ms=8, zorder=4)
    ax.plot(2, WR, "o", color=cor, ms=8, zorder=4)
    linea = dict(arrowstyle="-", color="#5F5E5A", lw=0.8, ls="--")
    ax.annotate(r"$W^{L}_{i+1/2}=W_i+\frac{1}{2}s_i$", xy=(2.03, WL), xytext=(2.15, 2.05),
                arrowprops=linea, fontsize=13)
    ax.annotate(r"$W^{R}_{i+1/2}=W_{i+1}-\frac{1}{2}s_{i+1}$", xy=(2.03, WR), xytext=(2.12, 3.95),
                arrowprops=linea, fontsize=13)
    for x, y0, y1, nombre in [(0.5, W[0], W[1], "a"), (1.5, W[1], W[2], "b")]:
        ax.plot([x - 0.1, x + 0.5], [y1, y1], color=gris, lw=1, ls=":", zorder=1)
        ax.annotate("", xy=(x, y1), xytext=(x, y0),
                    arrowprops=dict(arrowstyle="<->", color="#2C2C2A", lw=1.1), zorder=5)
        ax.text(x + 0.05, (y0 + y1) / 2, "$%s$" % nombre, fontsize=15, va="center")
    ax.text(1.96, 4.4, r"cara $i+\frac{1}{2}$", ha="right", color=cor, fontsize=12)
    for k, nombre in enumerate([r"celda $i-1$", r"celda $i$", r"celda $i+1$"]):
        ax.text(k + 0.5, 0.05, nombre, ha="center", fontsize=12)
    ax.plot([], [], color=gris, lw=2.2, label=r"valor medio $W_i$")
    ax.plot([], [], color=mor, lw=2.2, label=r"reconstrucción con pendiente $s_i$")
    ax.legend(loc="upper left", frameon=False, fontsize=11, bbox_to_anchor=(0.0, 0.97))
    ax.set_xlim(-0.05, 3.05)
    ax.set_ylim(-0.1, 4.7)
    ax.set_xticks([])
    ax.set_yticks([])
    for lado in ["top", "right", "left"]:
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_position(("data", 0.35))
    fig.tight_layout()
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    dibujar(sys.argv[1] if len(sys.argv) > 1 else "results/esquema_muscl.png")
