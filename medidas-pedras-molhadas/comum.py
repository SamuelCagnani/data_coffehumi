#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import re
import sys
from pathlib import Path

_RAIZ_REPO = Path(__file__).resolve().parent.parent
if str(_RAIZ_REPO) not in sys.path:
    sys.path.insert(0, str(_RAIZ_REPO))

from coffehumi.dados import (
    COLUNA_CORRENTE,
    COLUNA_TEMPO,
    FORMATO_TEMPO,
    PADRAO_CSV,
    SEPARADOR,
    Ensaio,
    carregar_ensaio,
    carregar_ensaios,
    extrair_peso,
    listar_arquivos,
    rotulo_peso,
    rotulos_ensaios,
)
from coffehumi.graficos import DPI
from coffehumi.series import (
    JANELA_S,
    JANELA_SUAVIZACAO_PICO_S,
    PASSO_DESLIZAMENTO_S,
    PASSO_GRADE_S,
    alinhar_pico,
    comparar_segmentos,
    correlacao_pearson,
    criar_grade,
    extrair_segmento,
    interpolar_na_grade,
    localizar_pico,
    localizar_pico_inicial,
    matriz_pearson,
    matriz_similaridade_inicial,
    normalizar_janelas,
    normalizar_linhas,
)

PASTA_PADRAO = Path(__file__).resolve().parent


def sufixo_figura(pasta: Path) -> str:
    nome = Path(pasta).name.lower()
    if "molhada" in nome:
        return "molhada"
    if "seca" in nome:
        return "seca"
    return re.sub(r"\W+", "-", Path(pasta).name)


def nome_amigavel(pasta: Path) -> str:
    nome = Path(pasta).name
    if "molhada" in nome.lower():
        return "Pedra Molhada"
    if "seca" in nome.lower():
        return "Pedra Seca"
    return nome
