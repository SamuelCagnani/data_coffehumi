from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from coffehumi import config, dados, series
from coffehumi.analises import (
    diferencas,
    dtw_comparacoes,
    dtw_series,
    inicializacao,
    series_temporais,
)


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

    def test_repetibilidade_identicas(self):
        ensaios = [
            criar_ensaio("100kgA.csv", 100),
            criar_ensaio("100kgB.csv", 100),
        ]
        linhas = dtw_comparacoes.calcular_repetibilidade(ensaios)
        self.assertEqual(len(linhas), 1)
        self.assertAlmostEqual(linhas[0]["distancia_dtw"], 0.0)
        resumo = dtw_comparacoes.resumir_repetibilidade(linhas)
        self.assertEqual(
            list(resumo.columns),
            ["peso", "n_pares", "dtw_media", "dtw_desvio", "dtw_min", "dtw_max"],
        )
        self.assertTrue(
            dtw_comparacoes.resumir_repetibilidade([]).empty
        )

    def test_entre_pesos_matriz(self):
        medias = {
            100: np.array([1.0, 2.0, 3.0]),
            200: np.array([1.5, 2.5, 3.5]),
            300: np.array([2.0, 2.0, 4.0]),
        }
        linhas, matriz, pesos = dtw_comparacoes.calcular_entre_pesos(medias)
        self.assertEqual(pesos, [100, 200, 300])
        np.testing.assert_allclose(matriz, matriz.T)
        np.testing.assert_allclose(np.diag(matriz), 0.0)
        self.assertEqual(len(linhas), 3)
        self.assertEqual(
            set(linhas[0]),
            {
                "peso_a",
                "peso_b",
                "distancia_dtw",
                "distancia_euclidiana",
                "razao_dtw_euclidiana",
            },
        )

    def test_dtw_series_grao_bico(self):
        cfg_gb = config.obter_dataset("grao-bico")
        medias = {
            100: np.array([1.0, 2.0, 3.0]),
            200: np.array([1.0, 2.0, 4.0]),
            300: np.array([2.0, 2.0, 5.0]),
        }
        resultado = dtw_series.calcular_dtw_series(cfg_gb, medias)
        self.assertEqual(set(resultado), {"pares", "caminhos", "distancias"})
        self.assertEqual(resultado["pares"], [(200, 100), (300, 200)])
        for par in resultado["pares"]:
            self.assertIn(par, resultado["caminhos"])
            self.assertIn(par, resultado["distancias"])


if __name__ == "__main__":
    unittest.main()
