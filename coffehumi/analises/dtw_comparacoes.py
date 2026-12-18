from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from coffehumi.dados import agrupar_por_peso
from coffehumi.dtw import distancia_dtw


def calcular_repetibilidade(ensaios) -> list[dict]:
    linhas: list[dict] = []
    for peso, lista in sorted(agrupar_por_peso(ensaios).items()):
        if len(lista) < 2:
            continue
        for ensaio_a, ensaio_b in combinations(lista, 2):
            linhas.append(
                {
                    "peso": peso,
                    "ensaio_a": ensaio_a.nome,
                    "ensaio_b": ensaio_b.nome,
                    "distancia_dtw": distancia_dtw(
                        ensaio_a.corrente, ensaio_b.corrente
                    ),
                }
            )
    return linhas


def resumir_repetibilidade(linhas: list[dict]) -> pd.DataFrame:
    if not linhas:
        return pd.DataFrame()
    tabela = pd.DataFrame(linhas)
    return (
        tabela.groupby("peso")["distancia_dtw"]
        .agg(
            n_pares="count",
            dtw_media="mean",
            dtw_desvio="std",
            dtw_min="min",
            dtw_max="max",
        )
        .reset_index()
    )


def calcular_entre_pesos(
    medias: dict[int, np.ndarray],
) -> tuple[list[dict], np.ndarray, list[int]]:
    pesos = sorted(medias)
    linhas: list[dict] = []
    matriz = np.zeros((len(pesos), len(pesos)), dtype=float)

    for i, peso_a in enumerate(pesos):
        for j in range(i + 1, len(pesos)):
            peso_b = pesos[j]
            serie_a = medias[peso_a]
            serie_b = medias[peso_b]

            distancia = distancia_dtw(serie_a, serie_b)
            matriz[i, j] = distancia
            matriz[j, i] = distancia

            euclidiana = float(np.linalg.norm(serie_a - serie_b))
            if euclidiana > 0:
                razao = distancia / euclidiana
            else:
                razao = float("nan")

            linhas.append(
                {
                    "peso_a": peso_a,
                    "peso_b": peso_b,
                    "distancia_dtw": distancia,
                    "distancia_euclidiana": euclidiana,
                    "razao_dtw_euclidiana": razao,
                }
            )

    return linhas, matriz, pesos
