#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import comum

CAMINHO_SCRIPT = Path(__file__).resolve().with_name(
    "janela-deslizante-pearson.py"
)
ESPECIFICACAO = importlib.util.spec_from_file_location(
    "janela_deslizante_pearson", CAMINHO_SCRIPT
)
modulo = importlib.util.module_from_spec(ESPECIFICACAO)
ESPECIFICACAO.loader.exec_module(modulo)


def criar_ensaio(
    nome: str = "360kgTeste.csv",
    peso: int = 360,
    duracao_s: float = 30.0,
    deslocamento_s: float = 0.0,
) -> comum.Ensaio:
    tempo = np.arange(0.0, duracao_s + 1e-9, comum.PASSO_GRADE_S)
    t = tempo - deslocamento_s
    corrente = (
        5.0
        + 0.04 * t
        + 2.2 * np.exp(-((t - 1.3) ** 2) / 0.02)
        + 1.5 * np.exp(-((t - 9.1) ** 2) / 1.1)
        + 3.0 * np.exp(-((t - 20.0) ** 2) / 1.3)
        + 1.1 * np.exp(-((t - 25.0) ** 2) / 0.5)
    )
    return comum.Ensaio(Path(nome), nome, peso, tempo, corrente)


class TestCompararMesmoInstante(unittest.TestCase):
    def test_series_identicas_tem_correlacao_um(self):
        a = criar_ensaio("360kgA.csv")
        b = criar_ensaio("360kgB.csv")

        tabela = modulo.comparar_mesmo_instante(a, b, 5.0)

        self.assertEqual(len(tabela), 101)
        self.assertTrue(
            {"inicio_s", "fim_s", "n_amostras", "correlacao"}.issubset(
                tabela.columns
            )
        )
        np.testing.assert_allclose(tabela["correlacao"], 1.0, atol=1e-9)
        np.testing.assert_allclose(tabela["fim_s"] - tabela["inicio_s"], 5.0)
        np.testing.assert_allclose(tabela["n_amostras"], 101)

    def test_series_deslocadas_reduzem_a_correlacao(self):
        a = criar_ensaio("360kgA.csv")
        b = criar_ensaio("360kgB.csv", deslocamento_s=8.0)

        tabela = modulo.comparar_mesmo_instante(a, b, 5.0)

        self.assertTrue(np.all(tabela["correlacao"] >= -1.0))
        self.assertTrue(np.all(tabela["correlacao"] <= 1.0))
        self.assertLess(float(tabela["correlacao"].min()), 0.99)


class TestResumir(unittest.TestCase):
    def test_resume_estatisticas_e_instantes_extremos(self):
        tabela = pd.DataFrame(
            {
                "inicio_s": [0.0, 0.25, 0.5],
                "fim_s": [5.0, 5.25, 5.5],
                "n_amostras": [101, 101, 101],
                "correlacao": [0.5, 0.9, 0.7],
            }
        )

        resumo = modulo.resumir(tabela, 5.0)

        self.assertEqual(resumo["n_janelas"], 3)
        self.assertAlmostEqual(resumo["correlacao_media"], 0.7)
        self.assertAlmostEqual(resumo["correlacao_mediana"], 0.7)
        self.assertAlmostEqual(resumo["correlacao_min"], 0.5)
        self.assertAlmostEqual(resumo["correlacao_max"], 0.9)
        self.assertEqual(resumo["correlacao_min_inicio_s"], 0.0)
        self.assertEqual(resumo["correlacao_max_inicio_s"], 0.25)
        self.assertEqual(resumo["janela_s"], 5.0)


if __name__ == "__main__":
    unittest.main()
