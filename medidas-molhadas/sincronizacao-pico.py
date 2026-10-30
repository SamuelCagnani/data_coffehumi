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


def plotar_heatmap(
    matriz: np.ndarray,
    rotulos: list[str],
    caminho: Path,
    titulo: str,
    rotulo_cor: str,
    vmin: float,
    vmax: float,
    formato: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    imagem = ax.imshow(matriz, cmap="coolwarm", vmin=vmin, vmax=vmax)
    fig.colorbar(imagem, ax=ax, label=rotulo_cor)

    ax.set_xticks(range(len(rotulos)))
    ax.set_xticklabels(rotulos, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(rotulos)))
    ax.set_yticklabels(rotulos, fontsize=8)
    ax.set_xlabel("Ensaio alvo")
    ax.set_ylabel("Ensaio do pico")
    ax.set_title(titulo)

    limite = max(abs(vmin), abs(vmax))
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            valor = matriz[i, j]
            cor = "white" if abs(valor) > 0.6 * limite else "black"
            ax.text(
                j,
                i,
                format(valor, formato),
                ha="center",
                va="center",
                fontsize=6,
                color=cor,
            )

    fig.tight_layout()
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def plotar_exemplo(
    ensaio_pico: comum.Ensaio,
    ensaio_alvo: comum.Ensaio,
    resultado: dict[str, float],
    caminho: Path,
    titulo: str,
) -> None:
    grade = comum.criar_grade(0.0, comum.JANELA_S)
    segmento, inicio_segmento = comum.extrair_segmento(
        ensaio_pico,
        resultado["t_pico_a_s"],
        comum.JANELA_S,
    )

    t_pico_alvo = comum.localizar_pico(ensaio_alvo)
    segmento_alvo, inicio_alvo_pico = comum.extrair_segmento(
        ensaio_alvo,
        t_pico_alvo,
        comum.JANELA_S,
    )

    fig, (ax_antes, ax_depois) = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        gridspec_kw={"height_ratios": [1, 1]},
    )

    ax_antes.plot(
        ensaio_pico.tempo_s,
        ensaio_pico.corrente,
        color="#4C72B0",
        linewidth=1.2,
        label=ensaio_pico.nome,
    )
    ax_antes.plot(
        grade + inicio_segmento,
        segmento,
        color="#DD8452",
        linewidth=2.2,
        label="Segmento do pico",
    )
    ax_antes.plot(
        ensaio_alvo.tempo_s,
        ensaio_alvo.corrente,
        color="#55A868",
        linewidth=1.2,
        alpha=0.8,
        label=ensaio_alvo.nome,
    )
    ax_antes.plot(
        grade + inicio_alvo_pico,
        segmento_alvo,
        color="black",
        linewidth=1.6,
        linestyle="--",
        label="Pico do alvo (sem alinhamento)",
    )
    ax_antes.set_title("Antes do alinhamento")
    ax_antes.set_xlabel("Tempo decorrido (s)")
    ax_antes.set_ylabel("Corrente (A)")
    ax_antes.grid(True, linestyle="--", alpha=0.4)
    ax_antes.legend(fontsize=7, ncol=2)

    ax_depois.plot(
        ensaio_alvo.tempo_s,
        ensaio_alvo.corrente,
        color="#55A868",
        linewidth=1.2,
        label=ensaio_alvo.nome,
    )
    ax_depois.plot(
        grade + resultado["inicio_alvo_b_s"],
        segmento,
        color="#DD8452",
        linewidth=2.2,
        label="Segmento do pico alinhado",
    )
    ax_depois.axvspan(
        resultado["inicio_alvo_b_s"],
        resultado["inicio_alvo_b_s"] + comum.JANELA_S,
        color="#DD8452",
        alpha=0.12,
    )
    ax_depois.set_title(
        f"Depois do alinhamento (lag = {resultado['lag_s']:+.2f} s, "
        f"r = {resultado['correlacao']:.3f})"
    )
    ax_depois.set_xlabel("Tempo decorrido (s)")
    ax_depois.set_ylabel("Corrente (A)")
    ax_depois.grid(True, linestyle="--", alpha=0.4)
    ax_depois.legend(fontsize=8)

    fig.suptitle(titulo, fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def main() -> None:
    ensaios = comum.carregar_ensaios(comum.PASTA_PADRAO)
    rotulos = comum.rotulos_ensaios(ensaios)
    n = len(ensaios)

    sufixo = comum.sufixo_figura(comum.PASTA_PADRAO)
    regiao = comum.nome_amigavel(comum.PASTA_PADRAO)

    linhas = []
    lag_matriz = np.zeros((n, n), dtype=float)
    corr_matriz = np.eye(n, dtype=float)

    print("=" * 70)
    print(f"Pasta analisada : {comum.PASTA_PADRAO}")
    print(f"Ensaios lidos   : {n}")
    print(f"Segmento do pico: {comum.JANELA_S:.0f} s centrados no pico")
    print(f"Passo           : {comum.PASSO_DESLIZAMENTO_S:.2f} s")
    print("=" * 70)

    for i, ensaio_pico in enumerate(ensaios):
        for j, ensaio_alvo in enumerate(ensaios):
            if i == j:
                continue

            resultado = comum.alinhar_pico(ensaio_pico, ensaio_alvo)
            lag_matriz[i, j] = resultado["lag_s"]
            corr_matriz[i, j] = resultado["correlacao"]

            linhas.append(
                {
                    "ensaio_pico": ensaio_pico.nome,
                    "peso_pico": ensaio_pico.peso,
                    "ensaio_alvo": ensaio_alvo.nome,
                    "peso_alvo": ensaio_alvo.peso,
                    "t_pico_s": resultado["t_pico_a_s"],
                    "inicio_segmento_s": resultado["inicio_segmento_a_s"],
                    "melhor_inicio_alvo_s": resultado["inicio_alvo_b_s"],
                    "lag_s": resultado["lag_s"],
                    "correlacao": resultado["correlacao"],
                }
            )

    tabela = pd.DataFrame(linhas)
    arq_csv = comum.PASTA_PADRAO / f"sincronizacao-pico-{sufixo}.csv"
    tabela.to_csv(arq_csv, index=False, float_format="%.6f")

    limite_lag = max(1.0, float(np.max(np.abs(lag_matriz))))
    arq_lag = comum.PASTA_PADRAO / f"sincronizacao-pico-lag-{sufixo}.png"
    plotar_heatmap(
        lag_matriz,
        rotulos,
        arq_lag,
        f"Lag do alinhamento pelo pico - {regiao}",
        "Lag (s)",
        -limite_lag,
        limite_lag,
        "+.2f",
    )

    arq_corr = comum.PASTA_PADRAO / f"sincronizacao-pico-correlacao-{sufixo}.png"
    plotar_heatmap(
        corr_matriz,
        rotulos,
        arq_corr,
        f"Correlacao maxima do alinhamento pelo pico - {regiao}",
        "Correlacao de Pearson",
        -1.0,
        1.0,
        ".2f",
    )

    melhor = tabela.sort_values("correlacao", ascending=False).iloc[0]
    ensaio_pico = next(e for e in ensaios if e.nome == melhor["ensaio_pico"])
    ensaio_alvo = next(e for e in ensaios if e.nome == melhor["ensaio_alvo"])
    resultado_melhor = {
        "t_pico_a_s": float(melhor["t_pico_s"]),
        "inicio_segmento_a_s": float(melhor["inicio_segmento_s"]),
        "inicio_alvo_b_s": float(melhor["melhor_inicio_alvo_s"]),
        "lag_s": float(melhor["lag_s"]),
        "correlacao": float(melhor["correlacao"]),
    }
    arq_exemplo = comum.PASTA_PADRAO / f"sincronizacao-pico-exemplo-{sufixo}.png"
    plotar_exemplo(
        ensaio_pico,
        ensaio_alvo,
        resultado_melhor,
        arq_exemplo,
        f"Exemplo de alinhamento pelo pico - {regiao}",
    )

    print(f"\nAlinhamentos calculados : {len(tabela)}")
    print("\nMaiores correlacoes")
    for linha in tabela.sort_values("correlacao", ascending=False).head(5).itertuples():
        print(
            f"  r={linha.correlacao:+.3f} | lag {linha.lag_s:+6.2f} s | "
            f"{linha.ensaio_pico} -> {linha.ensaio_alvo}"
        )

    print("\nMaiores lags absolutos")
    for linha in tabela.reindex(tabela["lag_s"].abs().sort_values(ascending=False).index).head(5).itertuples():
        print(
            f"  lag {linha.lag_s:+6.2f} s | r={linha.correlacao:+.3f} | "
            f"{linha.ensaio_pico} -> {linha.ensaio_alvo}"
        )

    print(f"\nCSV salvo : {arq_csv}")
    print(f"PNG lag   : {arq_lag}")
    print(f"PNG corr  : {arq_corr}")
    print(f"PNG exemplo: {arq_exemplo}")


if __name__ == "__main__":
    main()
