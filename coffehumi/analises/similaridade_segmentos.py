from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from coffehumi import series
from coffehumi.dados import Ensaio


def nome_seguro(nome: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", Path(nome).stem).strip("_")


def calcular_similaridade_segmentos(ensaios: list[Ensaio]) -> dict:
    n = len(ensaios)
    resumo: list[dict] = []
    detalhes: list[dict] = []
    matriz_melhor = np.eye(n, dtype=float)

    for i, ensaio_a in enumerate(ensaios):
        for j in range(i + 1, n):
            ensaio_b = ensaios[j]
            inicios_a, inicios_b, matriz = series.comparar_segmentos(
                ensaio_a, ensaio_b
            )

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

            detalhes.append(
                {
                    "nome_arquivo": (
                        f"{nome_seguro(ensaio_a.nome)}__"
                        f"{nome_seguro(ensaio_b.nome)}.csv"
                    ),
                    "inicios_a": inicios_a,
                    "inicios_b": inicios_b,
                    "matriz": matriz,
                }
            )

    return {
        "tabela": pd.DataFrame(resumo),
        "matriz_melhor": matriz_melhor,
        "detalhes": detalhes,
    }
