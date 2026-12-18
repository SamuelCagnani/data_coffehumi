#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Estatisticas do experimento de janela deslizante com correlacao de Pearson.

Le o resumo e os detalhes gerados por janela-deslizante-pearson.py e calcula,
para cada tamanho de janela:
    - correlacao maxima e minima (e o inicio da janela onde ocorreram);
    - moda estimada por KDE (dados continuos);
    - moda apos arredondar para 2 casas;
    - media, mediana e desvio padrao.

Saida:
    janela-deslizante-pearson-estatisticas-<seca|molhada>.csv

Como executar:
    .venv/bin/python medidas-molhadas/janela-deslizante-pearson/janela-deslizante-pearson-estatisticas.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

PASTA_ANALISE = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA_ANALISE.parent))

import comum

SUFIXO = comum.sufixo_figura(comum.PASTA_PADRAO)
PASTA_DETALHE = PASTA_ANALISE / "detalhes"
ARQ_RESUMO = PASTA_ANALISE / f"janela-deslizante-pearson-resumo-{SUFIXO}.csv"
ARQ_SAIDA = (
    PASTA_ANALISE / f"janela-deslizante-pearson-estatisticas-{SUFIXO}.csv"
)


def moda_kde(valores: np.ndarray) -> float:
    """Estimativa continua da moda usando densidade kernel gaussiana."""
    valores = np.asarray(valores, dtype=float)
    kde = gaussian_kde(valores)
    grade = np.linspace(valores.min(), valores.max(), 4000)
    return float(grade[np.argmax(kde(grade))])


def moda_arredondada(valores: np.ndarray, casas: int = 2) -> float:
    """Moda pratica: valor mais frequente apos arredondar para 'casas'."""
    arredondados = np.round(np.asarray(valores, dtype=float), casas)
    valores_unicos, contagens = np.unique(arredondados, return_counts=True)
    return float(valores_unicos[np.argmax(contagens)])


def main() -> None:
    resumo = pd.read_csv(ARQ_RESUMO)

    linhas: list[dict] = []
    for _, registro in resumo.sort_values("janela_s").iterrows():
        janela_s = float(registro["janela_s"])
        arquivo_detalhe = PASTA_DETALHE / f"detalhe-{int(janela_s)}s.csv"
        detalhe = pd.read_csv(arquivo_detalhe)
        correlacoes = detalhe["correlacao"].to_numpy(dtype=float)

        linhas.append(
            {
                "janela_s": janela_s,
                "n_janelas": int(registro["n_janelas"]),
                "correlacao_max": float(registro["correlacao_max"]),
                "correlacao_max_inicio_s": float(
                    registro["correlacao_max_inicio_s"]
                ),
                "correlacao_min": float(registro["correlacao_min"]),
                "correlacao_min_inicio_s": float(
                    registro["correlacao_min_inicio_s"]
                ),
                "moda_kde": moda_kde(correlacoes),
                "moda_2casas": moda_arredondada(correlacoes),
                "correlacao_media": float(registro["correlacao_media"]),
                "correlacao_mediana": float(registro["correlacao_mediana"]),
                "correlacao_desvio": float(registro["correlacao_desvio"]),
            }
        )

    tabela = pd.DataFrame(linhas)
    tabela.to_csv(ARQ_SAIDA, index=False, float_format="%.6f")

    print(tabela.to_string(index=False))
    print(f"\nSalvo em: {ARQ_SAIDA}")


if __name__ == "__main__":
    main()
