from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from coffehumi import dtw, series
from coffehumi.dados import Ensaio

JANELA_S = series.JANELA_S


def preparar_recortes(
    ensaios: list[Ensaio],
    janela_s: float = JANELA_S,
) -> list[dict]:
    recortes: list[dict] = []
    for ensaio in ensaios:
        t_pico = series.localizar_pico_inicial(ensaio)
        segmento, inicio = series.extrair_segmento(ensaio, t_pico, janela_s)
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
                "serie_normalizada": series.normalizar_linhas(segmento[None, :])[0],
            }
        )
    return recortes


def calcular_matrizes(
    ensaios: list[Ensaio],
    janela_s: float = JANELA_S,
) -> dict:
    recortes = preparar_recortes(ensaios, janela_s)
    n = len(recortes)
    distancias = np.zeros((n, n), dtype=float)
    similaridades = np.eye(n, dtype=float)

    linhas: list[dict] = []
    for i, j in combinations(range(n), 2):
        recorte_a = recortes[i]
        recorte_b = recortes[j]
        serie_a = recorte_a["serie_normalizada"]
        serie_b = recorte_b["serie_normalizada"]

        distancia = dtw.distancia_dtw(serie_a, serie_b)
        caminho = dtw.caminho_dtw(serie_a, serie_b)
        lag_medio = float(
            np.mean(
                [(k_a - k_b) * series.PASSO_GRADE_S for k_a, k_b in caminho]
            )
        )
        similaridade = dtw.distancia_para_similaridade(distancia, serie_a.size)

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
    ensaios: list[Ensaio],
) -> pd.DataFrame:
    nomes = [ensaio.nome for ensaio in ensaios]
    return pd.DataFrame(matriz, index=nomes, columns=nomes)
