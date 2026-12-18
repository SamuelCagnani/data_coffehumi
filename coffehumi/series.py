from __future__ import annotations

import numpy as np
import pandas as pd

from coffehumi.dados import Ensaio, agrupar_por_peso

PASSO_GRADE_S = 0.05
JANELA_S = 5.0
PASSO_DESLIZAMENTO_S = 0.25
JANELA_SUAVIZACAO_PICO_S = 0.5


def criar_grade(inicio_s: float, fim_s: float, passo_s: float = PASSO_GRADE_S) -> np.ndarray:
    if fim_s < inicio_s:
        return np.empty(0, dtype=float)
    return np.arange(inicio_s, fim_s + passo_s * 0.5, passo_s)


def interpolar_na_grade(ensaio: Ensaio, grade: np.ndarray) -> np.ndarray:
    return np.interp(
        grade,
        ensaio.tempo_s,
        ensaio.corrente,
        left=np.nan,
        right=np.nan,
    )


def normalizar_linhas(matriz: np.ndarray) -> np.ndarray:
    matriz = np.atleast_2d(np.asarray(matriz, dtype=float))
    media = matriz.mean(axis=1, keepdims=True)
    desvio = matriz.std(axis=1, keepdims=True)
    divisor = np.where(desvio > 1e-12, desvio, 1.0)
    normalizada = (matriz - media) / divisor
    normalizada[desvio[:, 0] <= 1e-12] = 0.0
    return normalizada


def correlacao_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size != b.size:
        raise ValueError("As series precisam ter o mesmo numero de amostras.")
    a = a - a.mean()
    b = b - b.mean()
    denominador = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominador <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denominador)


def matriz_pearson(janelas_a: np.ndarray, janelas_b: np.ndarray) -> np.ndarray:
    if janelas_a.shape[1] != janelas_b.shape[1]:
        raise ValueError("As janelas precisam ter o mesmo numero de amostras.")
    matriz = (janelas_a @ janelas_b.T) / janelas_a.shape[1]
    return np.clip(matriz, -1.0, 1.0)


def normalizar_janelas(
    ensaio: Ensaio,
    janela_s: float = JANELA_S,
    passo_s: float = PASSO_DESLIZAMENTO_S,
) -> tuple[np.ndarray, np.ndarray]:
    if ensaio.duracao_s < janela_s:
        raise ValueError(
            f"'{ensaio.nome}' dura {ensaio.duracao_s:.2f} s e nao comporta "
            f"uma janela de {janela_s:.2f} s."
        )

    inicio_max = ensaio.duracao_s - janela_s
    inicios = np.arange(0.0, inicio_max + 1e-9, passo_s)
    inicios = inicios[inicios <= inicio_max + 1e-9]
    grade = criar_grade(0.0, janela_s)
    matriz = np.vstack([interpolar_na_grade(ensaio, grade + inicio) for inicio in inicios])
    return inicios, normalizar_linhas(matriz)


def matriz_similaridade_inicial(
    ensaios: list[Ensaio],
    janela_s: float = JANELA_S,
) -> np.ndarray:
    grade = criar_grade(0.0, janela_s)
    matriz = np.vstack([interpolar_na_grade(ensaio, grade) for ensaio in ensaios])
    janelas = normalizar_linhas(matriz)
    similaridades = matriz_pearson(janelas, janelas)
    np.fill_diagonal(similaridades, 1.0)
    return similaridades


def comparar_segmentos(
    ensaio_a: Ensaio,
    ensaio_b: Ensaio,
    janela_s: float = JANELA_S,
    passo_s: float = PASSO_DESLIZAMENTO_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inicios_a, janelas_a = normalizar_janelas(ensaio_a, janela_s, passo_s)
    inicios_b, janelas_b = normalizar_janelas(ensaio_b, janela_s, passo_s)
    return inicios_a, inicios_b, matriz_pearson(janelas_a, janelas_b)


def _serie_suavizada(
    ensaio: Ensaio,
    janela_suavizacao_s: float = JANELA_SUAVIZACAO_PICO_S,
) -> np.ndarray:
    passo_mediano = float(np.median(np.diff(ensaio.tempo_s)))
    n_amostras = max(1, int(round(janela_suavizacao_s / passo_mediano)))
    if n_amostras <= 1:
        return ensaio.corrente
    return (
        pd.Series(ensaio.corrente)
        .rolling(window=n_amostras, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )


def localizar_pico(
    ensaio: Ensaio,
    janela_suavizacao_s: float = JANELA_SUAVIZACAO_PICO_S,
) -> float:
    suavizada = _serie_suavizada(ensaio, janela_suavizacao_s)
    return float(ensaio.tempo_s[int(np.argmax(suavizada))])


def localizar_pico_inicial(
    ensaio: Ensaio,
    janela_suavizacao_s: float = JANELA_SUAVIZACAO_PICO_S,
    t_min_s: float = 0.5,
    t_max_s: float = 5.0,
    corrente_min_a: float = 4.0,
) -> float:
    suavizada = _serie_suavizada(ensaio, janela_suavizacao_s)

    primeiro = max(int(np.searchsorted(ensaio.tempo_s, t_min_s)), 1)
    ultimo = min(
        int(np.searchsorted(ensaio.tempo_s, t_max_s, side="right")),
        suavizada.size - 1,
    )
    if ultimo <= primeiro:
        raise ValueError(
            f"Faixa de busca do pico inicial invalida para '{ensaio.nome}'."
        )

    for indice in range(primeiro, ultimo):
        if (
            suavizada[indice] >= suavizada[indice - 1]
            and suavizada[indice] > suavizada[indice + 1]
            and suavizada[indice] >= corrente_min_a
        ):
            return float(ensaio.tempo_s[indice])

    indice_maximo = primeiro + int(np.argmax(suavizada[primeiro:ultimo]))
    return float(ensaio.tempo_s[indice_maximo])


def extrair_segmento(
    ensaio: Ensaio,
    centro_s: float,
    janela_s: float = JANELA_S,
) -> tuple[np.ndarray, float]:
    if ensaio.duracao_s < janela_s:
        raise ValueError(
            f"'{ensaio.nome}' dura {ensaio.duracao_s:.2f} s e nao comporta "
            f"uma janela de {janela_s:.2f} s."
        )

    inicio = centro_s - janela_s / 2.0
    inicio = min(max(inicio, 0.0), ensaio.duracao_s - janela_s)
    grade = criar_grade(0.0, janela_s)
    return interpolar_na_grade(ensaio, grade + inicio), inicio


def alinhar_pico(
    ensaio_a: Ensaio,
    ensaio_b: Ensaio,
    janela_s: float = JANELA_S,
    passo_s: float = PASSO_DESLIZAMENTO_S,
) -> dict[str, float]:
    t_pico_a = localizar_pico(ensaio_a)
    segmento, inicio_segmento = extrair_segmento(ensaio_a, t_pico_a, janela_s)
    segmento_normalizado = normalizar_linhas(segmento[None, :])[0]

    inicios_b, janelas_b = normalizar_janelas(ensaio_b, janela_s, passo_s)
    correlacoes = janelas_b @ segmento_normalizado / segmento_normalizado.size
    correlacoes = np.clip(correlacoes, -1.0, 1.0)

    melhor = int(np.argmax(correlacoes))
    inicio_alvo = float(inicios_b[melhor])

    return {
        "t_pico_a_s": t_pico_a,
        "inicio_segmento_a_s": float(inicio_segmento),
        "inicio_alvo_b_s": inicio_alvo,
        "lag_s": inicio_alvo - float(inicio_segmento),
        "correlacao": float(correlacoes[melhor]),
    }


def medias_janela_comum(
    ensaios: list[Ensaio], passo_s: float = PASSO_GRADE_S
) -> tuple[np.ndarray, dict[int, np.ndarray], float]:
    if not ensaios:
        raise ValueError("Lista de ensaios vazia.")
    janela = float(min(ensaio.duracao_s for ensaio in ensaios))
    grade = np.arange(0.0, janela, passo_s)
    grupos = agrupar_por_peso(ensaios)
    medias: dict[int, np.ndarray] = {}
    for peso, lista in sorted(grupos.items()):
        matriz = np.vstack([interpolar_na_grade(e, grade) for e in lista])
        medias[peso] = np.nanmean(matriz, axis=0)
    return grade, medias, janela
