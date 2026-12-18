#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import re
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


def nome_seguro(nome: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", Path(nome).stem).strip("_")


def salvar_detalhe(
    inicios_a: np.ndarray,
    inicios_b: np.ndarray,
    matriz: np.ndarray,
    caminho: Path,
) -> None:
    inicio_a = np.repeat(inicios_a, inicios_b.size)
    inicio_b = np.tile(inicios_b, inicios_a.size)
    tabela = pd.DataFrame(
        {
            "inicio_a_s": inicio_a,
            "inicio_b_s": inicio_b,
            "lag_s": inicio_b - inicio_a,
            "correlacao": matriz.ravel(),
        }
    )
    tabela.to_csv(caminho, index=False, float_format="%.4f")


def plotar_heatmap(
    matriz: np.ndarray,
    rotulos: list[str],
    caminho: Path,
    titulo: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    imagem = ax.imshow(matriz, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(imagem, ax=ax, label="Melhor correlacao de Pearson")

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
    n = len(ensaios)

    sufixo = comum.sufixo_figura(comum.PASTA_PADRAO)
    regiao = comum.nome_amigavel(comum.PASTA_PADRAO)
    pasta_detalhe = comum.PASTA_PADRAO / "similaridade-segmentos"
    pasta_detalhe.mkdir(exist_ok=True)

    resumo = []
    matriz_melhor = np.eye(n, dtype=float)

    print("=" * 70)
    print(f"Pasta analisada : {comum.PASTA_PADRAO}")
    print(f"Ensaios lidos   : {n}")
    print(f"Janela          : {comum.JANELA_S:.0f} s")
    print(f"Passo           : {comum.PASSO_DESLIZAMENTO_S:.2f} s")
    print("=" * 70)

    for i, ensaio_a in enumerate(ensaios):
        for j in range(i + 1, n):
            ensaio_b = ensaios[j]
            inicios_a, inicios_b, matriz = comum.comparar_segmentos(ensaio_a, ensaio_b)

            posicao = np.unravel_index(int(np.argmax(matriz)), matriz.shape)
            melhor_correlacao = float(matriz[posicao])
            inicio_a = float(inicios_a[posicao[0]])
            inicio_b = float(inicios_b[posicao[1]])

            matriz_melhor[i, j] = melhor_correlacao
            matriz_melhor[j, i] = melhor_correlacao

            resumo.append(
                {
                    "ensaio_a": ensaio_a.nome,
                    "peso_a": ensaio_a.peso,
                    "ensaio_b": ensaio_b.nome,
                    "peso_b": ensaio_b.peso,
                    "melhor_correlacao": melhor_correlacao,
                    "inicio_a_s": inicio_a,
                    "inicio_b_s": inicio_b,
                    "lag_s": inicio_b - inicio_a,
                    "n_janelas_a": int(inicios_a.size),
                    "n_janelas_b": int(inicios_b.size),
                }
            )

            arquivo_detalhe = pasta_detalhe / (
                f"{nome_seguro(ensaio_a.nome)}__{nome_seguro(ensaio_b.nome)}.csv"
            )
            salvar_detalhe(inicios_a, inicios_b, matriz, arquivo_detalhe)

    tabela_resumo = pd.DataFrame(resumo)
    arq_csv = comum.PASTA_PADRAO / f"similaridade-segmentos-resumo-{sufixo}.csv"
    arq_png = comum.PASTA_PADRAO / f"similaridade-segmentos-resumo-{sufixo}.png"

    tabela_resumo.to_csv(arq_csv, index=False, float_format="%.6f")
    plotar_heatmap(
        matriz_melhor,
        rotulos,
        arq_png,
        f"Melhor similaridade entre segmentos de {comum.JANELA_S:.0f} s - {regiao}",
    )

    print(f"\nPares comparados : {len(resumo)}")
    print(f"Detalhes por par  : {pasta_detalhe}")

    print("\nPares com maior similaridade")
    for linha in tabela_resumo.sort_values("melhor_correlacao", ascending=False).head(5).itertuples():
        print(
            f"  {linha.melhor_correlacao:+.3f} | {linha.ensaio_a} x {linha.ensaio_b} | "
            f"lag {linha.lag_s:+.2f} s"
        )

    print("\nPares com menor similaridade")
    for linha in tabela_resumo.sort_values("melhor_correlacao").head(5).itertuples():
        print(
            f"  {linha.melhor_correlacao:+.3f} | {linha.ensaio_a} x {linha.ensaio_b} | "
            f"lag {linha.lag_s:+.2f} s"
        )

    print(f"\nCSV resumo : {arq_csv}")
    print(f"PNG resumo : {arq_png}")


if __name__ == "__main__":
    main()
