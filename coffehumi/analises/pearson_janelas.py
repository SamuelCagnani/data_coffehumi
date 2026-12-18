from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from coffehumi.dados import Ensaio
from coffehumi.series import (
    PASSO_DESLIZAMENTO_S,
    correlacao_pearson,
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
        if n_amostras < 2:
            continue

        correlacao = correlacao_pearson(normalizadas[0], normalizadas[1])
        linhas.append(
            {
                "inicio_s": float(inicio),
                "fim_s": float(inicio + janela_s),
                "n_amostras": n_amostras,
                "correlacao": correlacao,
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
    melhor = tabela.loc[tabela["correlacao"].idxmax()]
    pior = tabela.loc[tabela["correlacao"].idxmin()]
    return {
        "arquivo_a": arquivo_a,
        "arquivo_b": arquivo_b,
        "janela_s": janela_s,
        "passo_s": passo_s,
        "n_janelas": int(len(tabela)),
        "correlacao_media": float(tabela["correlacao"].mean()),
        "correlacao_mediana": float(tabela["correlacao"].median()),
        "correlacao_desvio": float(tabela["correlacao"].std(ddof=0)),
        "correlacao_min": float(pior["correlacao"]),
        "correlacao_min_inicio_s": float(pior["inicio_s"]),
        "correlacao_max": float(melhor["correlacao"]),
        "correlacao_max_inicio_s": float(melhor["inicio_s"]),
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


def moda_kde(valores: np.ndarray) -> float:
    valores = np.asarray(valores, dtype=float)
    if valores.size == 0:
        return float("nan")
    if float(np.ptp(valores)) == 0.0:
        return float(valores[0])
    kde = gaussian_kde(valores)
    grade = np.linspace(valores.min(), valores.max(), 4000)
    return float(grade[np.argmax(kde(grade))])


def moda_arredondada(valores: np.ndarray, casas: int = 2) -> float:
    arredondados = np.round(np.asarray(valores, dtype=float), casas)
    valores_unicos, contagens = np.unique(arredondados, return_counts=True)
    return float(valores_unicos[np.argmax(contagens)])


def calcular_estatisticas(
    resumo: pd.DataFrame,
    detalhes: dict[float, pd.DataFrame],
) -> pd.DataFrame:
    linhas: list[dict] = []
    for _, registro in resumo.sort_values("janela_s").iterrows():
        janela_s = float(registro["janela_s"])
        detalhe = detalhes.get(janela_s)
        if detalhe is None:
            detalhe = next(
                tabela
                for janela, tabela in detalhes.items()
                if float(janela) == janela_s
            )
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
    return pd.DataFrame(linhas)
