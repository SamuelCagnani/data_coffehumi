#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot-dtw-series.py
==================

Objetivo
--------
Comparar as series temporais medias de cada peso (kg) usando Dynamic Time
Warping (DTW), em vez da subtracao ponto a ponto do plot-diferencas-series.py.

Diferente da subtracao ponto a ponto, o DTW alinha as duas series de forma
nao linear antes de compara-las: ele encontra a melhor correspondencia entre
os instantes de cada serie, permitindo que picos e vales deslocados no tempo
sejam pareados corretamente. O resultado tem duas partes:

  * a DISTANCIA DTW (o quanto as series diferem apos o alinhamento);
  * o CAMINHO DE WARPING (quais instantes de uma serie foram pareados com
    quais instantes da outra).

Fluxo
-----
  1. Le todos os .csv da pasta onde este script esta salvo;
  2. Converte a coluna "Tempo" (HH:MM:SS.mmm) em tempo decorrido (s) contado
     da primeira amostra de cada ensaio;
  3. Agrupa por peso (extraido do nome, ex.: "220kg") e calcula a media ponto
     a ponto de cada peso numa grade de tempo comum;
  4. Limita tudo a uma JANELA COMUM = 0 ate a menor duracao entre TODOS os
     ensaios da pasta;
  5. Para cada par de pesos definido, calcula o DTW e gera tres figuras:
       - dtw-diferencas-*.png : diferenca alinhada A[i]-B[j] ao longo do
         caminho de warping (uma linha por par);
       - dtw-alinhamento-*.png: as duas series sobrepostas com o caminho de
         warping desenhado (um subplot por par);
       - dtw-distancias-*.png : distancia DTW normalizada por par (barras).

Pares de comparacao
-------------------
- Pasta "seca"    : 100-vazio, 200-vazio, 200-100  (vazio = 0 kg)
- Pasta "molhada" : diferencas entre pesos CONSECUTIVOS
                   (ex.: 240-220, 260-240, ...)

Implementacao do DTW
--------------------
O DTW e implementado aqui "na mao" com numpy (programacao dinamica O(N*M)),
sem dependencias extras. Custo local = |a[i]-b[j]| (distancia L1). A
distancia reportada e normalizada pelo numero de passos do caminho, para que
pares com duracoes diferentes sejam comparaveis.

Como executar
-------------
    python plot-dtw-series.py

Dependencias: numpy, pandas, matplotlib.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
# Backend "Agg": nao abre janela; apenas salva a imagem (reprodutivel).
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Saida UTF-8 no terminal do Windows (evita erro ao imprimir acentos).
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ---------------------------------------------------------------------------
# Configuracoes
# ---------------------------------------------------------------------------
PASTA = Path(__file__).resolve().parent   # pasta onde este script esta salvo
PADRAO_CSV = "*.csv"
SEPARADOR = ","
COLUNA_TEMPO = "Tempo"
COLUNA_CORRENTE = "Corrente"
FORMATO_TEMPO = "%H:%M:%S.%f"             # HH:MM:SS.milissegundos
PASSO_GRADE_S = 0.05                      # passo da grade de tempo comum (s)
CUSTO = "l1"                              # "l1" = |a-b| ; "l2" = (a-b)^2
MAX_COLUNAS = 3                           # maximo de subplots por linha
DPI = 150


# ---------------------------------------------------------------------------
# Funcoes auxiliares (leitura e preparo das series)
# ---------------------------------------------------------------------------
def nome_amigavel(pasta: Path) -> str:
    """Titulo legivel para o grafico, derivado do nome da pasta."""
    if "molhada" in pasta.name.lower():
        return "Pedra Molhada"
    if "seca" in pasta.name.lower():
        return "Pedra Seca"
    return pasta.name


def sufixo_figura(pasta: Path) -> str:
    """Sufixo curto do nome da imagem (ex.: 'medidas-secas' -> 'secas')."""
    nome = pasta.name.lower()
    if "molhada" in nome:
        return "molhadas"
    if "seca" in nome:
        return "secas"
    return re.sub(r"\W+", "-", pasta.name)


def rotulo_peso(peso: int) -> str:
    """Rotulo amigavel do peso: 0 vira 'vazio'."""
    return "vazio" if peso == 0 else f"{peso} kg"


def extrair_peso(nome_arquivo: str) -> int | None:
    """Extrai o peso (kg) do nome do arquivo, ex.: '220kgPedraMolhada(2).csv'."""
    encontrado = re.search(r"(\d+)\s*kg", nome_arquivo, flags=re.IGNORECASE)
    return int(encontrado.group(1)) if encontrado else None


def carregar_ensaio(caminho: Path) -> pd.DataFrame:
    """Le um CSV e devolve 'tempo_s' (segundos decorridos) e 'Corrente'."""
    df = pd.read_csv(caminho, sep=SEPARADOR)

    faltando = [c for c in (COLUNA_TEMPO, COLUNA_CORRENTE) if c not in df.columns]
    if faltando:
        raise ValueError(f"Colunas {faltando} nao encontradas em '{caminho.name}'.")

    instantes = pd.to_datetime(df[COLUNA_TEMPO], format=FORMATO_TEMPO)
    df["tempo_s"] = (instantes - instantes.iloc[0]).dt.total_seconds()
    return df[["tempo_s", COLUNA_CORRENTE]].copy()


def interpolar_na_grade(ensaio: pd.DataFrame, grade: np.ndarray) -> np.ndarray:
    """Reprojeta um ensaio na grade comum (NaN fora do intervalo do ensaio)."""
    return np.interp(
        grade,
        ensaio["tempo_s"].to_numpy(),
        ensaio[COLUNA_CORRENTE].to_numpy(),
        left=np.nan,
        right=np.nan,
    )


def definir_pares(pasta: Path, pesos: list[int]) -> list[tuple[int, int]]:
    """Define os pares (pesoA, pesoB) comparados via DTW.

    - Pasta seca : pares fixos relativos ao vazio (0 kg).
    - Pasta molhada: diferencas entre pesos consecutivos.
    """
    if "seca" in pasta.name.lower():
        return [(100, 0), (200, 0), (200, 100)]
    if "molhada" in pasta.name.lower():
        return [(atual, anterior) for anterior, atual in zip(pesos[:-1], pesos[1:])]
    return [(atual, anterior) for anterior, atual in zip(pesos[:-1], pesos[1:])]


# ---------------------------------------------------------------------------
# Dynamic Time Warping (implementado com numpy)
# ---------------------------------------------------------------------------
def dtw(a: np.ndarray, b: np.ndarray, custo: str = "l1"):
    """Calcula o DTW entre duas series 1-D.

    Devolve uma tupla:
        custo_total   -> soma do custo local ao longo do caminho otimo
        distancia     -> custo_total normalizado pelo tamanho do caminho
        caminho       -> lista de pares (i, j) alinhados (de (0,0) ao fim)

    A matriz de custo local usa |a[i]-b[j]| (L1) ou (a[i]-b[j])^2 (L2).
    A recorrencia classica e:
        D[i,j] = custo[i,j] + min(D[i-1,j], D[i,j-1], D[i-1,j-1])
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("As series nao podem ser vazias.")

    # Matriz de custo local, forma [n x m].
    if custo == "l2":
        C = (a[:, None] - b[None, :]) ** 2
    else:
        C = np.abs(a[:, None] - b[None, :])

    # Matriz de custo acumulado.
    D = np.full((n, m), np.inf, dtype=float)
    D[0, 0] = C[0, 0]
    for i in range(1, n):
        D[i, 0] = D[i - 1, 0] + C[i, 0]
    for j in range(1, m):
        D[0, j] = D[0, j - 1] + C[0, j]
    for i in range(1, n):
        for j in range(1, m):
            D[i, j] = C[i, j] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

    # Backtracking do canto inferior direito ate (0, 0).
    i, j = n - 1, m - 1
    caminho = [(i, j)]
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            candidatos = (D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
            passo = int(np.argmin(candidatos))
            if passo == 0:
                i, j = i - 1, j - 1
            elif passo == 1:
                i -= 1
            else:
                j -= 1
        caminho.append((i, j))
    caminho.reverse()

    custo_total = float(D[n - 1, m - 1])
    return custo_total, custo_total / len(caminho), caminho


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def figura_diferencas(pares, medias, grade, caminhos, destino: Path) -> None:
    """Diferenca alinhada A[i]-B[j] ao longo do caminho de warping."""
    fig, ax = plt.subplots(figsize=(11, 6))
    cores = plt.cm.viridis(np.linspace(0.0, 0.9, max(len(pares), 2)))

    for cor, (a, b) in zip(cores, pares):
        caminho = caminhos[(a, b)]
        i_idx = np.array([i for i, _ in caminho])
        j_idx = np.array([j for _, j in caminho])
        diferenca = medias[a][i_idx] - medias[b][j_idx]
        eixo_x = grade[i_idx]  # tempo da serie A (monotonico ao longo do caminho)
        rotulo = f"{rotulo_peso(a)} - {rotulo_peso(b)}"
        ax.plot(eixo_x, diferenca, color=cor, linewidth=1.8, label=rotulo)
        print(
            f"  {rotulo:>16} | dif. alinhada media {np.mean(diferenca):+5.2f} A | "
            f"faixa {np.min(diferenca):+5.2f} a {np.max(diferenca):+5.2f} A"
        )

    ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--", alpha=0.7)
    ax.set_title(f"Diferencas alinhadas por DTW - {nome_amigavel(PASTA)}")
    ax.set_xlabel("Tempo decorrido (s)")
    ax.set_ylabel("Diferenca de corrente (A)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Par (DTW)", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(destino, dpi=DPI)
    plt.close(fig)


def figura_alinhamento(pares, medias, grade, caminhos, destino: Path) -> None:
    """Overlay das duas series com o caminho de warping (um subplot por par)."""
    n = len(pares)
    ncols = min(MAX_COLUNAS, n)
    nrows = math.ceil(n / ncols)
    fig, eixos = plt.subplots(
        nrows, ncols, figsize=(4.0 * ncols, 3.0 * nrows), sharex=True, sharey=True
    )
    eixos = np.atleast_1d(eixos).ravel()

    for ax, (a, b) in zip(eixos, pares):
        caminho = caminhos[(a, b)]
        # Serie A (azul) e serie B (laranja) na grade comum.
        ax.plot(grade, medias[a], color="#1f77b4", linewidth=2.0)
        ax.plot(grade, medias[b], color="#ff7f0e", linewidth=2.0)
        # Linhas cinza conectando os instantes pareados pelo DTW.
        for i, j in caminho:
            ax.plot(
                [grade[i], grade[j]],
                [medias[a][i], medias[b][j]],
                color="gray",
                linewidth=0.5,
                alpha=0.4,
                zorder=0,
            )
        ax.set_title(f"{rotulo_peso(a)} - {rotulo_peso(b)}", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.3)

    for ax in eixos[n:]:
        ax.axis("off")
    for ax in eixos[-ncols:]:
        ax.set_xlabel("Tempo decorrido (s)")
    for i, ax in enumerate(eixos[:n]):
        if i % ncols == 0:
            ax.set_ylabel("Corrente (A)")

    fig.suptitle(
        f"Alinhamento DTW das series medias - {nome_amigavel(PASTA)}", fontsize=13
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color="#1f77b4", lw=2.0, label="serie A (peso maior)"),
            Line2D([0], [0], color="#ff7f0e", lw=2.0, label="serie B (peso menor)"),
            Line2D([0], [0], color="gray", lw=1.0, alpha=0.6, label="caminho DTW"),
        ],
        loc="lower center",
        ncol=3,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(destino, dpi=DPI)
    plt.close(fig)


def figura_distancias(pares, distancias, destino: Path) -> None:
    """Distancia DTW normalizada por par (grafico de barras)."""
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(pares)), 5))
    rotulos = [f"{rotulo_peso(a)} - {rotulo_peso(b)}" for a, b in pares]
    valores = [distancias[p] for p in pares]
    posicoes = np.arange(len(pares))
    cores = plt.cm.viridis(np.linspace(0.0, 0.9, max(len(pares), 2)))

    barras = ax.bar(posicoes, valores, color=cores, width=0.65)
    ax.bar_label(barras, fmt="%.3f", fontsize=9, padding=2)
    ax.set_xticks(posicoes)
    ax.set_xticklabels(rotulos, rotation=30, ha="right", fontsize=9)
    ax.set_title(
        f"Distancia DTW normalizada por par - {nome_amigavel(PASTA)}"
    )
    ax.set_ylabel("Distancia DTW media por passo (A)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(destino, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main() -> None:
    arquivos = sorted(PASTA.glob(PADRAO_CSV))
    if not arquivos:
        raise SystemExit(f"Nenhum arquivo CSV encontrado em: {PASTA}")

    # --- 1) Carrega os ensaios e agrupa por peso -------------------------
    grupos: dict[int, list[pd.DataFrame]] = {}
    for arquivo in arquivos:
        peso = extrair_peso(arquivo.name)
        if peso is None:
            print(f"[aviso] ignorando arquivo sem peso no nome: {arquivo.name}")
            continue
        grupos.setdefault(peso, []).append(carregar_ensaio(arquivo))

    pesos = sorted(grupos)

    # --- 2) Janela comum = menor duracao entre TODOS os ensaios ----------
    duracoes = [e["tempo_s"].iloc[-1] for lista in grupos.values() for e in lista]
    janela = min(duracoes)
    grade = np.arange(0.0, janela, PASSO_GRADE_S)

    print(f"Pasta analisada : {PASTA}")
    print(f"Arquivos lidos  : {len(arquivos)} | Pesos: {pesos}")
    print(f"Janela comum    : 0 a {janela:.1f} s ({grade.size} pontos)")
    print(f"Custo local DTW : {CUSTO}")
    print("-" * 60)

    # --- 3) Media de cada peso na grade comum ----------------------------
    medias: dict[int, np.ndarray] = {}
    for peso in pesos:
        matriz = np.vstack([interpolar_na_grade(e, grade) for e in grupos[peso]])
        medias[peso] = np.nanmean(matriz, axis=0)

    # --- 4) Define os pares e calcula o DTW ------------------------------
    pares = definir_pares(PASTA, pesos)
    for a, b in pares:
        if a not in medias or b not in medias:
            raise SystemExit(f"Par ({a}, {b}) requer peso inexistente na pasta.")

    caminhos: dict[tuple[int, int], list[tuple[int, int]]] = {}
    distancias: dict[tuple[int, int], float] = {}
    for par in pares:
        a, b = par
        _, distancia, caminho = dtw(medias[a], medias[b], custo=CUSTO)
        caminhos[par] = caminho
        distancias[par] = distancia
        print(
            f"  {rotulo_peso(a):>7} - {rotulo_peso(b):<7} | "
            f"distancia DTW {distancia:5.3f} A | passos {len(caminho)}"
        )
    print("-" * 60)

    # --- 5) Gera as tres figuras -----------------------------------------
    sufixo = sufixo_figura(PASTA)
    destino_dif = PASTA / f"dtw-diferencas-{sufixo}.png"
    destino_ali = PASTA / f"dtw-alinhamento-{sufixo}.png"
    destino_dis = PASTA / f"dtw-distancias-{sufixo}.png"

    figura_diferencas(pares, medias, grade, caminhos, destino_dif)
    figura_alinhamento(pares, medias, grade, caminhos, destino_ali)
    figura_distancias(pares, distancias, destino_dis)

    print(f"Figuras salvas em:\n  {destino_dif}\n  {destino_ali}\n  {destino_dis}")


if __name__ == "__main__":
    main()
