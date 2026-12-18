from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PADRAO_CSV = "*.csv"
SEPARADOR = ","
COLUNA_TEMPO = "Tempo"
COLUNA_CORRENTE = "Corrente"
FORMATO_TEMPO = "%H:%M:%S.%f"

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


def listar_arquivos(pasta: Path) -> list[Path]:
    arquivos = [
        caminho
        for caminho in Path(pasta).glob(PADRAO_CSV)
        if extrair_peso(caminho.name) is not None
    ]
    return sorted(arquivos, key=_chave_ordenacao)


def carregar_ensaio(caminho: Path) -> Ensaio:
    caminho = Path(caminho)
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
        caminho=caminho,
        nome=caminho.name,
        peso=peso,
        tempo_s=tempo_s,
        corrente=df[COLUNA_CORRENTE].to_numpy(dtype=float),
    )


def carregar_ensaios(pasta: Path) -> list[Ensaio]:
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


def agrupar_por_peso(ensaios):
    grupos = {}
    for ensaio in ensaios:
        grupos.setdefault(ensaio.peso, []).append(ensaio)
    return grupos


def selecionar_par(ensaios, par=None, par_padrao=None):
    if par is not None:
        por_nome = {e.nome: e for e in ensaios}
        faltando = [nome for nome in par if nome not in por_nome]
        if faltando:
            raise ValueError(f"Arquivos do par nao encontrados: {faltando}.")
        return por_nome[par[0]], por_nome[par[1]]
    if par_padrao is not None:
        return selecionar_par(ensaios, par=par_padrao)
    grupos = agrupar_por_peso(ensaios)
    candidatos = [peso for peso in sorted(grupos) if len(grupos[peso]) >= 2]
    if not candidatos:
        raise ValueError(
            "Nao ha peso com duas repeticoes para escolher um par automatico; "
            "passe --par A.csv B.csv."
        )
    escolhido = candidatos[-1]
    return grupos[escolhido][0], grupos[escolhido][1]
