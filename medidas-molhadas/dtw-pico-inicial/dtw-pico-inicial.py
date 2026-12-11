#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DTW todos-contra-todos dos recortes do pico inicial - Pedra Molhada.

Para cada ensaio, localiza o primeiro pico local da corrente (partida),
recorta 5 s em torno dele (com limite no inicio da serie), normaliza o
recorte por z-score e compara todos os pares com DTW.

Saidas geradas nesta pasta:
    picos-iniciais-molhada.csv
    pares-dtw-molhada.csv
    matriz-distancias-molhada.csv
    matriz-similaridade-molhada.csv
    dtw-pico-inicial-matriz-molhada.png
    dtw-pico-inicial-recortes-molhada.png

Como executar:
    .venv/bin/python medidas-molhadas/dtw-pico-inicial/dtw-pico-inicial.py
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from tslearn.metrics import dtw, dtw_path

PASTA_ANALISE = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA_ANALISE.parent))

import comum

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

JANELA_S = 5.0
SUFIXO = comum.sufixo_figura(comum.PASTA_PADRAO)
CMAP_MATRIZ = "RdYlGn"
COR_MEDIA = "#111111"


def distancia_para_similaridade(distancia: float, n_amostras: int) -> float:
    if n_amostras <= 0:
        return 0.0
    limite = 2.0 * np.sqrt(n_amostras)
    return float(np.clip(1.0 - distancia / limite, 0.0, 1.0))


def preparar_recortes(
    ensaios: list[comum.Ensaio],
    janela_s: float = JANELA_S,
) -> list[dict]:
    recortes: list[dict] = []
    for ensaio in ensaios:
        t_pico = comum.localizar_pico_inicial(ensaio)
        segmento, inicio = comum.extrair_segmento(ensaio, t_pico, janela_s)
        recortes.append(
            {
                "ensaio": ensaio,
                "t_pico_s": t_pico,
                "corrente_pico_a": float(
                    np.interp(t_pico, ensaio.tempo_s, ensaio.corrente)
                ),
                "inicio_s": float(inicio),
                "fim_s": float(inicio + janela_s),
                "serie_bruta": segmento,
                "serie_normalizada": comum.normalizar_linhas(segmento[None, :])[0],
            }
        )
    return recortes


def calcular_matrizes(
    ensaios: list[comum.Ensaio],
    janela_s: float = JANELA_S,
) -> dict:
    recortes = preparar_recortes(ensaios, janela_s)
    n = len(recortes)
    distancias = np.zeros((n, n), dtype=float)
    similaridades = np.eye(n, dtype=float)

    linhas: list[dict] = []
    for i in range(n):
        for j in range(i + 1, n):
            recorte_a = recortes[i]
            recorte_b = recortes[j]
            serie_a = recorte_a["serie_normalizada"]
            serie_b = recorte_b["serie_normalizada"]

            distancia = float(dtw(serie_a, serie_b))
            caminho, _ = dtw_path(serie_a, serie_b)
            lag_medio = float(
                np.mean([(k_a - k_b) * comum.PASSO_GRADE_S for k_a, k_b in caminho])
            )
            similaridade = distancia_para_similaridade(distancia, serie_a.size)

            distancias[i, j] = distancias[j, i] = distancia
            similaridades[i, j] = similaridades[j, i] = similaridade

            ensaio_a = recorte_a["ensaio"]
            ensaio_b = recorte_b["ensaio"]
            linhas.append(
                {
                    "ensaio_a": ensaio_a.nome,
                    "peso_a": ensaio_a.peso,
                    "ensaio_b": ensaio_b.nome,
                    "peso_b": ensaio_b.peso,
                    "n_amostras": int(serie_a.size),
                    "distancia_dtw": distancia,
                    "similaridade": similaridade,
                    "lag_medio_s": lag_medio,
                }
            )

    return {
        "recortes": recortes,
        "pares": pd.DataFrame(linhas),
        "distancias": distancias,
        "similaridades": similaridades,
    }


def tabela_picos(recortes: list[dict]) -> pd.DataFrame:
    linhas = []
    for recorte in recortes:
        ensaio = recorte["ensaio"]
        linhas.append(
            {
                "ensaio": ensaio.nome,
                "peso": ensaio.peso,
                "duracao_s": ensaio.duracao_s,
                "t_pico_inicial_s": recorte["t_pico_s"],
                "corrente_pico_a": recorte["corrente_pico_a"],
                "inicio_recorte_s": recorte["inicio_s"],
                "fim_recorte_s": recorte["fim_s"],
            }
        )
    return pd.DataFrame(linhas)


def matriz_com_rotulos(
    matriz: np.ndarray,
    ensaios: list[comum.Ensaio],
) -> pd.DataFrame:
    nomes = [ensaio.nome for ensaio in ensaios]
    return pd.DataFrame(matriz, index=nomes, columns=nomes)


def plotar_matriz(
    similaridades: np.ndarray,
    ensaios: list[comum.Ensaio],
    caminho: Path,
) -> None:
    rotulos = comum.rotulos_ensaios(ensaios)
    vmin = float(np.min(similaridades))

    fig, ax = plt.subplots(figsize=(10, 8))
    imagem = ax.imshow(
        similaridades,
        cmap=CMAP_MATRIZ,
        vmin=vmin,
        vmax=1.0,
    )
    fig.colorbar(imagem, ax=ax, label="Similaridade DTW (1 = identico)")

    ax.set_xticks(range(len(rotulos)))
    ax.set_xticklabels(rotulos, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(rotulos)))
    ax.set_yticklabels(rotulos, fontsize=8)
    ax.set_xlabel("Ensaio")
    ax.set_ylabel("Ensaio")
    ax.set_title(
        f"Similaridade DTW do pico inicial ({JANELA_S:.0f} s) - Pedra Molhada"
    )

    limite_cor = vmin + 0.6 * (1.0 - vmin)
    for i in range(similaridades.shape[0]):
        for j in range(similaridades.shape[1]):
            valor = similaridades[i, j]
            cor = "white" if valor > limite_cor else "black"
            ax.text(
                j,
                i,
                f"{valor:.3f}",
                ha="center",
                va="center",
                fontsize=6,
                color=cor,
            )

    fig.tight_layout()
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def plotar_recortes(
    recortes: list[dict],
    caminho: Path,
) -> None:
    tempos = comum.criar_grade(0.0, JANELA_S)
    pesos = np.array([recorte["ensaio"].peso for recorte in recortes], dtype=float)
    norm = Normalize(vmin=float(pesos.min()), vmax=float(pesos.max()))
    cmap = plt.get_cmap("viridis")

    fig, eixos = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    for recorte, peso in zip(recortes, pesos):
        cor = cmap(norm(peso))
        eixos[0].plot(
            tempos,
            recorte["serie_bruta"],
            color=cor,
            linewidth=1.0,
            alpha=0.45,
        )
        eixos[1].plot(
            tempos,
            recorte["serie_normalizada"],
            color=cor,
            linewidth=1.0,
            alpha=0.45,
        )

    brutas = np.vstack([recorte["serie_bruta"] for recorte in recortes])
    normalizadas = np.vstack(
        [recorte["serie_normalizada"] for recorte in recortes]
    )

    eixos[0].plot(
        tempos,
        brutas.mean(axis=0),
        color=COR_MEDIA,
        linewidth=2.4,
        linestyle="--",
        label="Media dos recortes",
    )
    eixos[1].plot(
        tempos,
        normalizadas.mean(axis=0),
        color=COR_MEDIA,
        linewidth=2.4,
        linestyle="--",
        label="Media dos recortes",
    )

    eixos[0].set_title("Recortes crus do pico inicial")
    eixos[0].set_ylabel("Corrente (A)")
    eixos[1].set_title("Recortes normalizados (z-score)")
    eixos[1].set_ylabel("Corrente normalizada")
    eixos[1].set_xlabel("Tempo dentro do recorte (s)")

    for eixo in eixos:
        eixo.grid(True, linestyle="--", alpha=0.3)
        eixo.legend(fontsize=9, loc="upper right")

    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=eixos,
        orientation="vertical",
        fraction=0.025,
        pad=0.02,
        label="Peso (kg)",
    )
    fig.suptitle(
        f"Recortes de {JANELA_S:.0f} s em torno do pico inicial - Pedra Molhada",
        fontsize=13,
    )
    fig.savefig(caminho, dpi=comum.DPI, bbox_inches="tight")
    plt.close(fig)


def imprimir_resumo(
    pares: pd.DataFrame,
    recortes: list[dict],
    caminho_matriz: Path,
    caminho_recortes: Path,
) -> None:
    print("\nPares mais similares")
    for linha in pares.sort_values("similaridade", ascending=False).head(5).itertuples():
        print(
            f"  {linha.similaridade:.3f} | {linha.ensaio_a} x {linha.ensaio_b} "
            f"| DTW = {linha.distancia_dtw:.3f}"
        )

    print("\nPares menos similares")
    for linha in pares.sort_values("similaridade").head(5).itertuples():
        print(
            f"  {linha.similaridade:.3f} | {linha.ensaio_a} x {linha.ensaio_b} "
            f"| DTW = {linha.distancia_dtw:.3f}"
        )

    medias = pd.concat(
        [
            pares[["ensaio_a", "similaridade"]].rename(
                columns={"ensaio_a": "ensaio"}
            ),
            pares[["ensaio_b", "similaridade"]].rename(
                columns={"ensaio_b": "ensaio"}
            ),
        ]
    ).groupby("ensaio")["similaridade"].mean()

    print("\nSeries mais atipicas (menor similaridade media)")
    for nome, media in medias.sort_values().head(3).items():
        print(f"  {media:.3f} | {nome}")

    print("\nPicos iniciais localizados")
    for recorte in recortes:
        print(
            f"  {recorte['ensaio'].nome:32} t = {recorte['t_pico_s']:5.2f} s "
            f"| I = {recorte['corrente_pico_a']:4.1f} A "
            f"| recorte {recorte['inicio_s']:.2f}-{recorte['fim_s']:.2f} s"
        )

    print(f"\nMatriz DTW : {caminho_matriz}")
    print(f"Recortes   : {caminho_recortes}")


def main() -> None:
    ensaios = comum.carregar_ensaios(comum.PASTA_PADRAO)
    resultado = calcular_matrizes(ensaios)

    pares = resultado["pares"]
    recortes = resultado["recortes"]

    arq_picos = PASTA_ANALISE / f"picos-iniciais-{SUFIXO}.csv"
    arq_pares = PASTA_ANALISE / f"pares-dtw-{SUFIXO}.csv"
    arq_distancias = PASTA_ANALISE / f"matriz-distancias-{SUFIXO}.csv"
    arq_similaridades = PASTA_ANALISE / f"matriz-similaridade-{SUFIXO}.csv"
    arq_matriz = PASTA_ANALISE / f"dtw-pico-inicial-matriz-{SUFIXO}.png"
    arq_recortes = PASTA_ANALISE / f"dtw-pico-inicial-recortes-{SUFIXO}.png"

    tabela_picos(recortes).to_csv(arq_picos, index=False, float_format="%.6f")
    pares.to_csv(arq_pares, index=False, float_format="%.6f")
    matriz_com_rotulos(resultado["distancias"], ensaios).to_csv(
        arq_distancias, float_format="%.6f"
    )
    matriz_com_rotulos(resultado["similaridades"], ensaios).to_csv(
        arq_similaridades, float_format="%.6f"
    )

    plotar_matriz(resultado["similaridades"], ensaios, arq_matriz)
    plotar_recortes(recortes, arq_recortes)

    print("=" * 74)
    print("DTW todos-contra-todos do pico inicial - Pedra Molhada")
    print("=" * 74)
    print(f"Ensaios          : {len(ensaios)}")
    print(f"Pares comparados : {len(pares)}")
    print(f"Janela do recorte: {JANELA_S:.0f} s")
    print(f"Normalizacao     : z-score por recorte")
    print(f"Passo da grade   : {comum.PASSO_GRADE_S:.2f} s")

    imprimir_resumo(pares, recortes, arq_matriz, arq_recortes)

    print("\nCSVs gerados")
    print(f"  Picos        : {arq_picos}")
    print(f"  Pares        : {arq_pares}")
    print(f"  Distancias   : {arq_distancias}")
    print(f"  Similaridades: {arq_similaridades}")
    print("\nConcluido.")


if __name__ == "__main__":
    main()
