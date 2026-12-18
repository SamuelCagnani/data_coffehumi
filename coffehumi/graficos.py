from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DPI = 150


def salvar_csv(
    tabela, caminho: Path, float_format: str = "%.6f", index: bool = False
) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(caminho, index=index, float_format=float_format)


def salvar_figura(fig, caminho: Path, bbox_inches=None) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=DPI, bbox_inches=bbox_inches)
    plt.close(fig)


def plotar_heatmap(
    matriz,
    rotulos,
    caminho: Path,
    titulo: str,
    rotulo_cor: str = "Valor",
    vmin: float = -1.0,
    vmax: float = 1.0,
    formato: str = ".2f",
    eixo_x: str = "Ensaio",
    eixo_y: str = "Ensaio",
) -> None:
    matriz = np.asarray(matriz, dtype=float)
    n_rotulos = len(rotulos)
    lado = max(6.0, 0.45 * n_rotulos + 2.0)
    fig, ax = plt.subplots(figsize=(lado, lado))
    imagem = ax.imshow(matriz, cmap="coolwarm", vmin=vmin, vmax=vmax)

    barra = fig.colorbar(imagem, ax=ax)
    barra.set_label(rotulo_cor)

    posicoes = np.arange(n_rotulos)
    ax.set_xticks(posicoes)
    ax.set_yticks(posicoes)
    ax.set_xticklabels(rotulos, rotation=45, ha="right")
    ax.set_yticklabels(rotulos)
    ax.set_xlabel(eixo_x)
    ax.set_ylabel(eixo_y)
    ax.set_title(titulo)

    limite_cor = 0.6 * max(abs(vmin), abs(vmax))
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            valor = matriz[i, j]
            cor = "white" if abs(valor) > limite_cor else "black"
            ax.text(
                j,
                i,
                f"{valor:{formato}}",
                ha="center",
                va="center",
                color=cor,
                fontsize=6,
            )

    fig.tight_layout()
    salvar_figura(fig, caminho)
