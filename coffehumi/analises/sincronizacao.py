from __future__ import annotations

import numpy as np
import pandas as pd

from coffehumi import series
from coffehumi.dados import Ensaio


def calcular_sincronizacao_pico(ensaios: list[Ensaio]) -> dict:
    n = len(ensaios)
    linhas: list[dict] = []
    lag_matriz = np.zeros((n, n), dtype=float)
    corr_matriz = np.eye(n, dtype=float)

    for i, ensaio_pico in enumerate(ensaios):
        for j, ensaio_alvo in enumerate(ensaios):
            if i == j:
                continue

            resultado = series.alinhar_pico(ensaio_pico, ensaio_alvo)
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

    return {
        "tabela": pd.DataFrame(linhas),
        "lag": lag_matriz,
        "corr": corr_matriz,
    }
