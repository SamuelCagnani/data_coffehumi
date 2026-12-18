from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from coffehumi import config, dados, series
from coffehumi.analises import (
    comparativo_media_primeiro,
    diferencas,
    dtw_comparacoes,
    dtw_janelas,
    dtw_series,
    inicializacao,
    pearson_janelas,
    pico_inicial,
    series_temporais,
    similaridade_segmentos,
    sincronizacao,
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

    def test_comparativo_media_primeiro(self):
        ensaio = dados.Ensaio(
            Path("100kgA.csv"),
            "100kgA.csv",
            100,
            np.array([0.0, 0.5, 1.0, 1.5]),
            np.array([1.0, 3.0, 5.0, 7.0]),
        )
        tabela = comparativo_media_primeiro.agregar_por_segundo(ensaio)
        self.assertEqual(list(tabela.columns), [
            "segundo", "corrente_media", "corrente_primeiro"
        ])
        self.assertEqual(tabela["segundo"].tolist(), [0, 1])
        self.assertEqual(tabela["corrente_media"].tolist(), [2.0, 6.0])
        self.assertEqual(tabela["corrente_primeiro"].tolist(), [1.0, 5.0])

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

    def test_dtw_janelas_identicas(self):
        a = criar_ensaio("100kgA.csv", 100, duracao_s=12.0)
        b = criar_ensaio("100kgB.csv", 100, duracao_s=12.0)
        tabela = dtw_janelas.comparar_mesmo_instante(a, b, 5.0)
        self.assertEqual(
            list(tabela.columns),
            [
                "inicio_s",
                "fim_s",
                "n_amostras",
                "distancia_dtw",
                "similaridade",
            ],
        )
        self.assertGreater(len(tabela), 0)
        np.testing.assert_allclose(tabela["similaridade"], 1.0, atol=1e-9)

        resumo = dtw_janelas.resumir(tabela, 5.0, 0.25, a.nome, b.nome)
        esperadas = {
            "arquivo_a",
            "arquivo_b",
            "janela_s",
            "passo_s",
            "n_janelas",
            "sim_media",
            "sim_mediana",
            "sim_desvio",
            "sim_min",
            "sim_min_inicio_s",
            "sim_max",
            "sim_max_inicio_s",
            "dtw_media",
            "dtw_mediana",
        }
        self.assertTrue(esperadas.issubset(resumo))
        self.assertEqual(resumo["arquivo_a"], a.nome)
        self.assertEqual(resumo["janela_s"], 5.0)
        self.assertEqual(resumo["passo_s"], 0.25)

        detalhes, resumo_df = dtw_janelas.analisar_janelas(
            a, b, janelas_s=(3, 5)
        )
        self.assertEqual(set(detalhes), {3.0, 5.0})
        self.assertEqual(len(resumo_df), 2)

    def test_pearson_janelas_identicas(self):
        a = criar_ensaio("100kgA.csv", 100, duracao_s=12.0)
        b = criar_ensaio("100kgB.csv", 100, duracao_s=12.0)
        tabela = pearson_janelas.comparar_mesmo_instante(a, b, 5.0)
        self.assertEqual(
            list(tabela.columns),
            ["inicio_s", "fim_s", "n_amostras", "correlacao"],
        )
        np.testing.assert_allclose(tabela["correlacao"], 1.0, atol=1e-9)

        resumo = pearson_janelas.resumir(tabela, 5.0, 0.25, a.nome, b.nome)
        esperadas = {
            "arquivo_a",
            "arquivo_b",
            "janela_s",
            "passo_s",
            "n_janelas",
            "correlacao_media",
            "correlacao_mediana",
            "correlacao_desvio",
            "correlacao_min",
            "correlacao_min_inicio_s",
            "correlacao_max",
            "correlacao_max_inicio_s",
        }
        self.assertTrue(esperadas.issubset(resumo))

        detalhes, resumo_df = pearson_janelas.analisar_janelas(
            a, b, janelas_s=(3, 5)
        )
        self.assertEqual(set(detalhes), {3.0, 5.0})
        self.assertEqual(len(resumo_df), 2)

        estatisticas = pearson_janelas.calcular_estatisticas(
            resumo_df, detalhes
        )
        self.assertEqual(
            list(estatisticas.columns),
            [
                "janela_s",
                "n_janelas",
                "correlacao_max",
                "correlacao_max_inicio_s",
                "correlacao_min",
                "correlacao_min_inicio_s",
                "moda_kde",
                "moda_2casas",
                "correlacao_media",
                "correlacao_mediana",
                "correlacao_desvio",
            ],
        )
        self.assertEqual(len(estatisticas), 2)

    def test_pico_inicial_matrizes(self):
        def criar_ensaio_pico(nome, peso, amplitude):
            tempo = np.arange(0.0, 60.0 + 1e-9, series.PASSO_GRADE_S)
            corrente = (
                5.0
                + amplitude * np.exp(-((tempo - 1.25) ** 2) / 0.02)
                + 1.5 * np.exp(-((tempo - 20.0) ** 2) / 8.0)
            )
            return dados.Ensaio(Path(nome), nome, peso, tempo, corrente)

        ensaios = [
            criar_ensaio_pico("100kgA.csv", 100, 2.0),
            criar_ensaio_pico("100kgB.csv", 100, 2.0),
            criar_ensaio_pico("200kgC.csv", 200, 0.5),
        ]
        resultado = pico_inicial.calcular_matrizes(ensaios)
        self.assertEqual(
            set(resultado), {"recortes", "pares", "distancias", "similaridades"}
        )
        distancias = resultado["distancias"]
        similaridades = resultado["similaridades"]
        self.assertEqual(len(resultado["pares"]), 3)
        np.testing.assert_allclose(np.diag(distancias), 0.0)
        np.testing.assert_allclose(np.diag(similaridades), 1.0)
        np.testing.assert_allclose(distancias, distancias.T)
        np.testing.assert_allclose(similaridades, similaridades.T)
        for recorte in resultado["recortes"]:
            self.assertEqual(recorte["serie_normalizada"].size, 101)

    def test_sincronizacao_pico_identicos(self):
        ensaios = [
            criar_ensaio("100kgA.csv", 100, deslocamento_s=-0.05),
            criar_ensaio("100kgB.csv", 100, deslocamento_s=-0.05),
        ]
        resultado = sincronizacao.calcular_sincronizacao_pico(ensaios)
        self.assertEqual(set(resultado), {"tabela", "lag", "corr"})
        self.assertEqual(
            list(resultado["tabela"].columns),
            [
                "ensaio_pico",
                "peso_pico",
                "ensaio_alvo",
                "peso_alvo",
                "t_pico_s",
                "inicio_segmento_s",
                "melhor_inicio_alvo_s",
                "lag_s",
                "correlacao",
            ],
        )
        np.testing.assert_allclose(resultado["lag"], resultado["lag"].T)
        np.testing.assert_allclose(resultado["lag"], 0.0)
        np.testing.assert_allclose(np.diag(resultado["corr"]), 1.0)
        np.testing.assert_allclose(resultado["corr"], 1.0, atol=1e-9)

    def test_similaridade_segmentos_identicos(self):
        ensaios = [
            criar_ensaio("100kgA.csv", 100),
            criar_ensaio("100kgB.csv", 100),
            criar_ensaio("200kgA.csv", 200, deslocamento_s=5.0),
        ]
        resultado = similaridade_segmentos.calcular_similaridade_segmentos(ensaios)
        self.assertEqual(set(resultado), {"tabela", "matriz_melhor", "detalhes"})
        self.assertEqual(resultado["matriz_melhor"].shape, (3, 3))
        self.assertEqual(len(resultado["detalhes"]), 3)
        for detalhe in resultado["detalhes"]:
            self.assertEqual(
                set(detalhe),
                {"nome_arquivo", "inicios_a", "inicios_b", "matriz"},
            )
        linha = resultado["tabela"].iloc[0]
        self.assertAlmostEqual(linha["melhor_correlacao"], 1.0, places=6)
        self.assertEqual(
            similaridade_segmentos.nome_seguro("100kg (2).csv"), "100kg_2"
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
