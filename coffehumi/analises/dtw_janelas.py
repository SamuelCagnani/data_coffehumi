from __future__ import annotations

import numpy as np
import pandas as pd

from coffehumi.dados import Ensaio
from coffehumi.dtw import distancia_dtw, distancia_para_similaridade
from coffehumi.series import (
    PASSO_DESLIZAMENTO_S,
    criar_grade,
    interpolar_na_grade,
    normalizar_linhas,
)

JANELAS_S = (3.0, 5.0, 7.0, 10.0)


def comparar_mesmo_instante(
    ensaio_a: Ensaio,
    ensaio_b: Ensaio,
    janela_s: float,
    passo_s: float = PASSO_DESLIZAMENTO_S,
) -> pd.DataFrame:
    duracao_comum = min(ensaio_a.duracao_s, ensaio_b.duracao_s)
    if duracao_comum < janela_s:
        raise ValueError(
            f"Duracao comum ({duracao_comum:.2f} s) menor que a janela "
            f"de {janela_s:.1f} s."
        )

    grade = criar_grade(0.0, janela_s)
    ultimo_inicio = duracao_comum - janela_s
    inicios = np.arange(0.0, ultimo_inicio + 1e-9, passo_s)
    inicios = inicios[inicios <= ultimo_inicio + 1e-9]

    linhas: list[dict] = []
    for inicio in inicios:
        janela_a = interpolar_na_grade(ensaio_a, grade + inicio)
        janela_b = interpolar_na_grade(ensaio_b, grade + inicio)
        validos = np.isfinite(janela_a) & np.isfinite(janela_b)
        if not np.any(validos):
            continue

        normalizadas = normalizar_linhas(
            np.vstack([janela_a[validos], janela_b[validos]])
        )
        n_amostras = int(normalizadas.shape[1])
        distancia = distancia_dtw(normalizadas[0], normalizadas[1])
        similaridade = distancia_para_similaridade(distancia, n_amostras)

        linhas.append(
            {
                "inicio_s": float(inicio),
                "fim_s": float(inicio + janela_s),
                "n_amostras": n_amostras,
                "distancia_dtw": distancia,
                "similaridade": similaridade,
            }
        )

    return pd.DataFrame(linhas)


def resumir(
    tabela: pd.DataFrame,
    janela_s: float,
    passo_s: float,
    arquivo_a: str,
    arquivo_b: str,
) -> dict:
    melhor = tabela.loc[tabela["similaridade"].idxmax()]
    pior = tabela.loc[tabela["similaridade"].idxmin()]
    return {
        "arquivo_a": arquivo_a,
        "arquivo_b": arquivo_b,
        "janela_s": janela_s,
        "passo_s": passo_s,
        "n_janelas": int(len(tabela)),
        "sim_media": float(tabela["similaridade"].mean()),
        "sim_mediana": float(tabela["similaridade"].median()),
        "sim_desvio": float(tabela["similaridade"].std(ddof=0)),
        "sim_min": float(pior["similaridade"]),
        "sim_min_inicio_s": float(pior["inicio_s"]),
        "sim_max": float(melhor["similaridade"]),
        "sim_max_inicio_s": float(melhor["inicio_s"]),
        "dtw_media": float(tabela["distancia_dtw"].mean()),
        "dtw_mediana": float(tabela["distancia_dtw"].median()),
    }


def analisar_janelas(
    ensaio_a: Ensaio,
    ensaio_b: Ensaio,
    janelas_s=JANELAS_S,
    passo_s: float = PASSO_DESLIZAMENTO_S,
) -> tuple[dict[float, pd.DataFrame], pd.DataFrame]:
    detalhes: dict[float, pd.DataFrame] = {}
    resumos: list[dict] = []
    for janela in janelas_s:
        janela = float(janela)
        tabela = comparar_mesmo_instante(ensaio_a, ensaio_b, janela, passo_s)
        detalhes[janela] = tabela
        resumos.append(
            resumir(tabela, janela, passo_s, ensaio_a.nome, ensaio_b.nome)
        )
    return detalhes, pd.DataFrame(resumos)
