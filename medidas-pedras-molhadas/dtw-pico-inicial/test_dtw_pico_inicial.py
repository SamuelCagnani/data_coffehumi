#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import comum

CAMINHO_SCRIPT = Path(__file__).resolve().with_name("dtw-pico-inicial.py")
ESPECIFICACAO = importlib.util.spec_from_file_location(
    "dtw_pico_inicial", CAMINHO_SCRIPT
)
modulo = importlib.util.module_from_spec(ESPECIFICACAO)
ESPECIFICACAO.loader.exec_module(modulo)


def criar_ensaio(nome: str, peso: int, amplitude: float) -> comum.Ensaio:
    tempo = np.arange(0.0, 60.0 + 1e-9, comum.PASSO_GRADE_S)
    corrente = (
        5.0
        + amplitude * np.exp(-((tempo - 1.25) ** 2) / 0.02)
        + 1.5 * np.exp(-((tempo - 20.0) ** 2) / 8.0)
    )
    return comum.Ensaio(Path(nome), nome, peso, tempo, corrente)


class TestMatrizesDtw(unittest.TestCase):
    def test_todos_contra_todos(self):
        ensaios = [
            criar_ensaio("100kgA.csv", 100, 2.0),
            criar_ensaio("100kgB.csv", 100, 2.0),
            criar_ensaio("200kgC.csv", 200, 0.5),
        ]

        resultado = modulo.calcular_matrizes(ensaios)

        distancias = resultado["distancias"]
        similaridades = resultado["similaridades"]

        self.assertEqual(len(resultado["pares"]), 3)
        self.assertEqual(len(resultado["recortes"]), 3)
        np.testing.assert_allclose(np.diag(distancias), 0.0)
        np.testing.assert_allclose(np.diag(similaridades), 1.0)
        np.testing.assert_allclose(distancias, distancias.T)
        np.testing.assert_allclose(similaridades, similaridades.T)
        self.assertTrue(np.all(similaridades >= 0.0))
        self.assertTrue(np.all(similaridades <= 1.0))

        par_identico = resultado["pares"].iloc[0]
        self.assertAlmostEqual(par_identico["distancia_dtw"], 0.0, places=6)
        self.assertAlmostEqual(par_identico["similaridade"], 1.0, places=6)

        for recorte in resultado["recortes"]:
            self.assertEqual(recorte["serie_normalizada"].size, 101)


if __name__ == "__main__":
    unittest.main()
