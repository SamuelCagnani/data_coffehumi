#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot-comparativo-media-primeiro.py
==================================

Objetivo
--------
Comparar, para cada peso (kg), a MEDIA POR SEGUNDO com o PRIMEIRO VALOR da
serie temporal bruta de cada segundo.

A terminologia segue o notebook do DadosInversor
(processamento_corrente.ipynb). Para cada ensaio, o tempo e agrupado por
segundo inteiro (contado da primeira amostra) e, dentro de cada segundo,
calcula-se:

    corrente_media     -> media da corrente (A) naquele segundo
    corrente_primeiro  -> primeiro ponto bruto de corrente (A) daquele segundo

Em seguida, para cada peso, a media ponto a ponto ENTRE os ensaios e feita
para as duas metricas e as curvas sao sobrepostas em um subplot. Assim da
para ver em que instantes o primeiro valor bruto difere da media do segundo
(em especial no segundo 0, onde o primeiro ponto ainda e o transiente inicial).

Como executar
-------------
    python plot-comparativo-media-primeiro.py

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
MAX_COLUNAS = 4                           # maximo de subplots por linha
DPI = 150


# ---------------------------------------------------------------------------
# Funcoes auxiliares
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
    """Le um CSV e devolve uma linha por segundo com as duas metricas.

    Colunas resultantes:
        segundo            -> segundo inteiro decorrido desde a 1a amostra
        corrente_media     -> media da corrente dentro do segundo
        corrente_primeiro  -> primeiro ponto bruto da corrente no segundo
    """
    df = pd.read_csv(caminho, sep=SEPARADOR)

    faltando = [c for c in (COLUNA_TEMPO, COLUNA_CORRENTE) if c not in df.columns]
    if faltando:
        raise ValueError(f"Colunas {faltando} nao encontradas em '{caminho.name}'.")

    instantes = pd.to_datetime(df[COLUNA_TEMPO], format=FORMATO_TEMPO)
    df["segundo"] = (instantes - instantes.iloc[0]).dt.total_seconds().astype(int)

    agrupado = df.groupby("segundo")[COLUNA_CORRENTE]
    return pd.DataFrame(
        {
            "corrente_media": agrupado.mean(),
            "corrente_primeiro": agrupado.first(),
        }
    ).reset_index()


def media_entre_ensaios(
    ensaios: list[pd.DataFrame], grade: np.ndarray, coluna: str
) -> np.ndarray:
    """Media ponto a ponto de uma metrica entre os ensaios, na grade comum.

    Cada ensaio e reprojetado na grade por reindex; onde ele nao cobre o
    segundo pedido o valor fica NaN, de modo que a media ignore essas regioes.
    """
    matriz = np.vstack(
        [
            pd.Series(e[coluna].to_numpy(), index=e["segundo"])
            .reindex(grade)
            .to_numpy()
            for e in ensaios
        ]
    )
    return np.nanmean(matriz, axis=0)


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
    if not pesos:
        raise SystemExit("Nenhum ensaio com peso reconhecivel no nome.")

    print(f"Pasta analisada : {PASTA}")
    print(f"Arquivos lidos  : {len(arquivos)} | Pesos: {pesos}")
    print("-" * 60)

    # --- 2) Prepara a grade de subplots ----------------------------------
    n = len(pesos)
    ncols = min(MAX_COLUNAS, n)
    nrows = math.ceil(n / ncols)
    fig, eixos = plt.subplots(
        nrows, ncols, figsize=(3.4 * ncols, 2.8 * nrows), sharex=False, sharey=True
    )
    eixos = np.atleast_1d(eixos).ravel()

    # --- 3) Calcula as medias entre ensaios e plota ----------------------
    for ax, peso in zip(eixos, pesos):
        ensaios = grupos[peso]

        # Grade comum do grupo: 0 ate a MENOR duracao, para que todos os
        # ensaios contribuam em todos os segundos (comparacao estrita).
        menor_duracao = min(e["segundo"].max() for e in ensaios)
        grade = np.arange(0, menor_duracao + 1)

        # Media entre ensaios das duas metricas na grade comum do peso.
        media = media_entre_ensaios(ensaios, grade, "corrente_media")
        primeiro = media_entre_ensaios(ensaios, grade, "corrente_primeiro")
        diferenca = media - primeiro

        ax.plot(grade, media, color="#1f77b4", linewidth=2.0)
        ax.plot(grade, primeiro, color="#d62728", linewidth=1.6, linestyle="--")
        ax.set_title(f"{rotulo_peso(peso)} (n={len(ensaios)})", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)

        print(
            f"  {rotulo_peso(peso):>7} | {len(ensaios)} ensaio(s) | "
            f"|media-primeiro| medio {np.nanmean(np.abs(diferenca)):4.3f} A | "
            f"p95 {np.nanquantile(np.abs(diferenca), 0.95):4.3f} A | "
            f"max {np.nanmax(np.abs(diferenca)):4.3f} A | "
            f"seg0 media {media[0]:4.2f} vs primeiro {primeiro[0]:4.2f} A"
        )

    # --- 4) Acabamento ---------------------------------------------------
    for ax in eixos[n:]:
        ax.axis("off")

    for ax in eixos[-ncols:]:
        ax.set_xlabel("Tempo (s)")
    for i, ax in enumerate(eixos[:n]):
        if i % ncols == 0:
            ax.set_ylabel("Corrente (A)")

    fig.suptitle(
        f"Comparativo media por segundo vs primeiro valor - {nome_amigavel(PASTA)}",
        fontsize=13,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color="#1f77b4", lw=2.0, label="media por segundo"),
            Line2D(
                [0], [0], color="#d62728", lw=1.6, ls="--",
                label="primeiro valor do segundo",
            ),
        ],
        loc="lower center",
        ncol=2,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))

    # --- 5) Salvar -------------------------------------------------------
    destino = PASTA / f"comparativo-media-primeiro-{sufixo_figura(PASTA)}.png"
    fig.savefig(destino, dpi=DPI)
    plt.close(fig)
    print("-" * 60)
    print(f"Grafico salvo em : {destino}")


if __name__ == "__main__":
    main()
