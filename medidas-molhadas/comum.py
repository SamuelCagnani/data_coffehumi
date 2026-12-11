#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PASTA_PADRAO = Path(__file__).resolve().parent
PADRAO_CSV = "*.csv"
SEPARADOR = ","
COLUNA_TEMPO = "Tempo"
COLUNA_CORRENTE = "Corrente"
FORMATO_TEMPO = "%H:%M:%S.%f"
PASSO_GRADE_S = 0.05
JANELA_S = 5.0
PASSO_DESLIZAMENTO_S = 0.25
JANELA_SUAVIZACAO_PICO_S = 0.5
DPI = 150

_PADRAO_PESO = re.compile(r"(\d+)\s*kg", flags=re.IGNORECASE)


@dataclass(frozen=True)
class Ensaio:
    caminho: Path
    nome: str
    peso: int
    tempo_s: np.ndarray
    corrente: np.ndarray

    @property
    def duracao_s(self) -> float:
        return float(self.tempo_s[-1])


def sufixo_figura(pasta: Path) -> str:
    nome = pasta.name.lower()
    if "molhada" in nome:
        return "molhada"
    if "seca" in nome:
        return "seca"
    return re.sub(r"\W+", "-", pasta.name)


def nome_amigavel(pasta: Path) -> str:
    if "molhada" in pasta.name.lower():
        return "Pedra Molhada"
    if "seca" in pasta.name.lower():
        return "Pedra Seca"
    return pasta.name


def rotulo_peso(peso: int) -> str:
    return "vazio" if peso == 0 else f"{peso} kg"


def extrair_peso(nome_arquivo: str) -> int | None:
    encontrado = _PADRAO_PESO.search(nome_arquivo)
    return int(encontrado.group(1)) if encontrado else None


def _chave_ordenacao(caminho: Path) -> tuple[int, int, str]:
    peso = extrair_peso(caminho.name)
    return (
        peso if peso is not None else 10**9,
        1 if "(" in caminho.name else 0,
        caminho.name.lower(),
    )


def listar_arquivos(pasta: Path = PASTA_PADRAO) -> list[Path]:
    arquivos = [
        caminho
        for caminho in Path(pasta).glob(PADRAO_CSV)
        if extrair_peso(caminho.name) is not None
    ]
    return sorted(arquivos, key=_chave_ordenacao)


def carregar_ensaio(caminho: Path) -> Ensaio:
    df = pd.read_csv(caminho, sep=SEPARADOR)

    faltando = [c for c in (COLUNA_TEMPO, COLUNA_CORRENTE) if c not in df.columns]
    if faltando:
        raise ValueError(f"Colunas {faltando} nao encontradas em '{caminho.name}'.")

    peso = extrair_peso(caminho.name)
    if peso is None:
        raise ValueError(f"Peso nao encontrado no nome do arquivo '{caminho.name}'.")

    instantes = pd.to_datetime(df[COLUNA_TEMPO], format=FORMATO_TEMPO)
    tempo_s = (instantes - instantes.iloc[0]).dt.total_seconds().to_numpy(dtype=float)

    return Ensaio(
        caminho=Path(caminho),
        nome=caminho.name,
        peso=peso,
        tempo_s=tempo_s,
        corrente=df[COLUNA_CORRENTE].to_numpy(dtype=float),
    )


def carregar_ensaios(pasta: Path = PASTA_PADRAO) -> list[Ensaio]:
    arquivos = listar_arquivos(pasta)
    if not arquivos:
        raise SystemExit(f"Nenhum arquivo CSV de ensaio encontrado em: {pasta}")
    ensaios = [carregar_ensaio(caminho) for caminho in arquivos]
    return sorted(ensaios, key=lambda ensaio: _chave_ordenacao(ensaio.caminho))


def rotulos_ensaios(ensaios: list[Ensaio]) -> list[str]:
    contagem: dict[int, int] = {}
    rotulos: list[str] = []
    for ensaio in ensaios:
        contagem[ensaio.peso] = contagem.get(ensaio.peso, 0) + 1
        rotulos.append(f"{rotulo_peso(ensaio.peso)} #{contagem[ensaio.peso]}")
    return rotulos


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


def localizar_pico(
    ensaio: Ensaio,
    janela_suavizacao_s: float = JANELA_SUAVIZACAO_PICO_S,
) -> float:
    passo_mediano = float(np.median(np.diff(ensaio.tempo_s)))
    n_amostras = max(1, int(round(janela_suavizacao_s / passo_mediano)))
    if n_amostras <= 1:
        suavizada = ensaio.corrente
    else:
        suavizada = (
            pd.Series(ensaio.corrente)
            .rolling(window=n_amostras, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )
    return float(ensaio.tempo_s[int(np.argmax(suavizada))])


def localizar_pico_inicial(
    ensaio: Ensaio,
    janela_suavizacao_s: float = JANELA_SUAVIZACAO_PICO_S,
    t_min_s: float = 0.5,
    t_max_s: float = 5.0,
    corrente_min_a: float = 4.0,
) -> float:
    passo_mediano = float(np.median(np.diff(ensaio.tempo_s)))
    n_amostras = max(1, int(round(janela_suavizacao_s / passo_mediano)))
    if n_amostras <= 1:
        suavizada = ensaio.corrente
    else:
        suavizada = (
            pd.Series(ensaio.corrente)
            .rolling(window=n_amostras, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )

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
