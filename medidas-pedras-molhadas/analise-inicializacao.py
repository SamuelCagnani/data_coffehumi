#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import comum

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def salvar_csv(ensaios: list[comum.Ensaio], matriz: np.ndarray, caminho: Path) -> None:
    linhas = []
    for i, ensaio_a in enumerate(ensaios):
        for j in range(i + 1, len(ensaios)):
            ensaio_b = ensaios[j]
            linhas.append(
                {
                    "ensaio_a": ensaio_a.nome,
                    "peso_a": ensaio_a.peso,
                    "ensaio_b": ensaio_b.nome,
                    "peso_b": ensaio_b.peso,
                    "correlacao": float(matriz[i, j]),
                }
            )
    pd.DataFrame(linhas).to_csv(caminho, index=False, float_format="%.6f")


def plotar_heatmap(
    matriz: np.ndarray,
    rotulos: list[str],
    caminho: Path,
    titulo: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    imagem = ax.imshow(matriz, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(imagem, ax=ax, label="Correlacao de Pearson")

    ax.set_xticks(range(len(rotulos)))
    ax.set_xticklabels(rotulos, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(rotulos)))
    ax.set_yticklabels(rotulos, fontsize=8)
    ax.set_xlabel("Ensaio")
    ax.set_ylabel("Ensaio")
    ax.set_title(titulo)

    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            valor = matriz[i, j]
            cor = "white" if abs(valor) > 0.6 else "black"
            ax.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=6, color=cor)

    fig.tight_layout()
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def main() -> None:
    ensaios = comum.carregar_ensaios(comum.PASTA_PADRAO)
    rotulos = comum.rotulos_ensaios(ensaios)
    matriz = comum.matriz_similaridade_inicial(ensaios)

    sufixo = comum.sufixo_figura(comum.PASTA_PADRAO)
    regiao = comum.nome_amigavel(comum.PASTA_PADRAO)

    arq_csv = comum.PASTA_PADRAO / f"similaridade-inicial-{sufixo}.csv"
    arq_png = comum.PASTA_PADRAO / f"similaridade-inicial-{sufixo}.png"

    salvar_csv(ensaios, matriz, arq_csv)
    plotar_heatmap(
        matriz,
        rotulos,
        arq_png,
        f"Similaridade dos primeiros {comum.JANELA_S:.0f} s - {regiao}",
    )

    pares = []
    for i, ensaio_a in enumerate(ensaios):
        for j in range(i + 1, len(ensaios)):
            pares.append((float(matriz[i, j]), ensaio_a.nome, ensaios[j].nome))

    print("=" * 70)
    print(f"Pasta analisada : {comum.PASTA_PADRAO}")
    print(f"Ensaios lidos   : {len(ensaios)}")
    print(f"Janela inicial  : 0 a {comum.JANELA_S:.0f} s")
    print("=" * 70)

    print("\nPares mais similares no inicio")
    for valor, nome_a, nome_b in sorted(pares, reverse=True)[:5]:
        print(f"  {valor:+.3f} | {nome_a} x {nome_b}")

    print("\nPares menos similares no inicio")
    for valor, nome_a, nome_b in sorted(pares)[:5]:
        print(f"  {valor:+.3f} | {nome_a} x {nome_b}")

    print(f"\nCSV salvo : {arq_csv}")
    print(f"PNG salvo : {arq_png}")


if __name__ == "__main__":
    main()
