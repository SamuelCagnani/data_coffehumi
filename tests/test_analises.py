from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from coffehumi import config, dados, series
from coffehumi.analises import diferencas, inicializacao, series_temporais


def criar_ensaio(nome, peso, duracao_s=40.0, deslocamento_s=0.0):
    tempo = np.arange(0.0, duracao_s + 1e-9, series.PASSO_GRADE_S)
    t = tempo - deslocamento_s
    corrente = 5.0 + 0.04 * t + 2.0 * np.exp(-((t - 10.0) ** 2) / 1.0)
    return dados.Ensaio(Path(nome), nome, peso, tempo, corrente)


class TestAnalisesSimples(unittest.TestCase):
    def test_series_temporais(self):
        r = series_temporais.calcular_medias_por_peso(
            [criar_ensaio("100kgA.csv", 100), criar_ensaio("100kgB.csv", 100, 50.0),
             criar_ensaio("200kgA.csv", 200, 30.0)]
        )
        self.assertEqual(r[100]["n"], 2)
        self.assertAlmostEqual(float(r[100]["grade"][-1]), 50.0, delta=series.PASSO_GRADE_S)

    def test_diferencas(self):
        cfg_seca = config.obter_dataset("pedra-seca")
        self.assertEqual(diferencas.definir_pares(cfg_seca, [0, 100, 200]),
                         [(100, 0), (200, 0), (200, 100)])
        cfg_gb = config.obter_dataset("grao-bico")
        self.assertEqual(diferencas.definir_pares(cfg_gb, [100, 200, 300]),
                         [(200, 100), (300, 200)])
        resultado = diferencas.calcular_diferencas(
            {100: np.array([1.0, 2.0]), 200: np.array([3.0, 5.0])}, [(200, 100)]
        )
        np.testing.assert_allclose(resultado[(200, 100)], [2.0, 3.0])

    def test_inicializacao(self):
        matriz, tabela = inicializacao.tabela_similaridade_inicial(
            [criar_ensaio("100kgA.csv", 100), criar_ensaio("100kgB.csv", 100),
             criar_ensaio("200kgA.csv", 200, deslocamento_s=5.0)]
        )
        np.testing.assert_allclose(np.diag(matriz), 1.0)
        self.assertEqual(len(tabela), 3)


if __name__ == "__main__":
    unittest.main()
