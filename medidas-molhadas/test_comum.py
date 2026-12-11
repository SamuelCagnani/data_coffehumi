#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import comum


def criar_ensaio(
    nome: str = "100kgTeste.csv",
    peso: int = 100,
    duracao_s: float = 70.0,
    deslocamento_s: float = 0.0,
    pico_s: float = 20.0,
) -> comum.Ensaio:
    tempo = np.arange(0.0, duracao_s + 1e-9, comum.PASSO_GRADE_S)
    t = tempo - deslocamento_s
    corrente = (
        5.0
        + 0.04 * t
        + 0.6 * np.exp(-((t - 4.3) ** 2) / 0.6)
        + 1.5 * np.exp(-((t - 9.1) ** 2) / 1.1)
        + 3.0 * np.exp(-((t - pico_s) ** 2) / 1.3)
        + 1.1 * np.exp(-((t - 23.7) ** 2) / 0.5)
        + 2.2 * np.exp(-((t - 37.4) ** 2) / 2.0)
        + 0.8 * np.exp(-((t - 51.2) ** 2) / 0.9)
    )
    return comum.Ensaio(Path(nome), nome, peso, tempo, corrente)


class TestUtilitarios(unittest.TestCase):
    def test_extrair_peso(self):
        self.assertEqual(comum.extrair_peso("220kgPedraMolhada(2).csv"), 220)
        self.assertEqual(comum.extrair_peso("0kgPedraSeca.csv"), 0)
        self.assertIsNone(comum.extrair_peso("resultado.csv"))

    def test_listar_arquivos_ignora_resultados(self):
        with tempfile.TemporaryDirectory() as pasta:
            pasta = Path(pasta)
            (pasta / "100kgA.csv").write_text("Tempo,Corrente\n", encoding="utf-8")
            (pasta / "100kgB(2).csv").write_text("Tempo,Corrente\n", encoding="utf-8")
            (pasta / "resultado.csv").write_text("x,y\n", encoding="utf-8")
            (pasta / "dtw-entre-pesos.csv").write_text("x,y\n", encoding="utf-8")

            arquivos = comum.listar_arquivos(pasta)

            self.assertEqual([a.name for a in arquivos], ["100kgA.csv", "100kgB(2).csv"])

    def test_carregar_ensaio_converte_tempo(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "100kgTeste.csv"
            caminho.write_text(
                "Tempo,Corrente\n00:00:01.000,0.0\n00:00:01.100,1.0\n",
                encoding="utf-8",
            )

            ensaio = comum.carregar_ensaio(caminho)

            self.assertEqual(ensaio.peso, 100)
            np.testing.assert_allclose(ensaio.tempo_s, [0.0, 0.1], atol=1e-9)
            np.testing.assert_allclose(ensaio.corrente, [0.0, 1.0])

    def test_carregar_ensaios_ordena_base_antes_da_repeticao(self):
        with tempfile.TemporaryDirectory() as pasta:
            pasta = Path(pasta)
            conteudo = "Tempo,Corrente\n00:00:00.000,1.0\n00:00:00.100,2.0\n"
            (pasta / "100kgB(2).csv").write_text(conteudo, encoding="utf-8")
            (pasta / "100kgA.csv").write_text(conteudo, encoding="utf-8")

            ensaios = comum.carregar_ensaios(pasta)

            self.assertEqual([e.nome for e in ensaios], ["100kgA.csv", "100kgB(2).csv"])


class TestCorrelacao(unittest.TestCase):
    def test_correlacao_de_serie_com_ela_mesma_e_um(self):
        sinal = np.sin(np.linspace(0.0, 10.0, 101))
        self.assertAlmostEqual(comum.correlacao_pearson(sinal, sinal), 1.0, places=6)

    def test_matriz_pearson_tem_diagonal_um(self):
        base = np.linspace(0.0, 5.0, 101)
        janelas = comum.normalizar_linhas(
            np.vstack([base, 2.0 * base + 3.0, np.sin(base)])
        )

        matriz = comum.matriz_pearson(janelas, janelas)

        np.testing.assert_allclose(np.diag(matriz), [1.0, 1.0, 1.0], atol=1e-9)
        self.assertTrue(np.all(matriz <= 1.0 + 1e-9))

    def test_janela_plana_nao_gera_nan(self):
        tempo = np.arange(0.0, 30.0 + 1e-9, comum.PASSO_GRADE_S)
        ensaio = comum.Ensaio(
            Path("100kgPlano.csv"),
            "100kgPlano.csv",
            100,
            tempo,
            np.full_like(tempo, 5.0),
        )

        inicios, janelas = comum.normalizar_janelas(ensaio)

        self.assertGreater(len(inicios), 0)
        self.assertTrue(np.all(np.isfinite(janelas)))
        np.testing.assert_allclose(janelas, 0.0)


class TestJanelasEDeslocamento(unittest.TestCase):
    def test_janela_proxima_do_fim_nao_ultrapassa_a_serie(self):
        tempo = np.arange(0.0, 69.489, comum.PASSO_GRADE_S)
        corrente = 5.0 + 3.0 * np.exp(-((tempo - 20.0) ** 2) / 8.0)
        ensaio = comum.Ensaio(
            Path("100kgFim.csv"),
            "100kgFim.csv",
            100,
            tempo,
            corrente,
        )

        inicios, janelas = comum.normalizar_janelas(ensaio)

        self.assertTrue(np.all(np.isfinite(janelas)))
        self.assertTrue(
            np.all(inicios + comum.JANELA_S <= ensaio.duracao_s + 1e-9)
        )

    def test_normalizar_janelas_recupera_deslocamento_conhecido(self):
        origem = criar_ensaio("100kgA.csv", deslocamento_s=0.0)
        deslocada = criar_ensaio("100kgB.csv", deslocamento_s=8.0)

        inicios_a, janelas_a = comum.normalizar_janelas(origem)
        inicios_b, janelas_b = comum.normalizar_janelas(deslocada)
        matriz = comum.matriz_pearson(janelas_a, janelas_b)

        i = int(np.argmin(np.abs(inicios_a - 17.5)))
        j = int(np.argmin(np.abs(inicios_b - 25.5)))

        self.assertGreater(matriz[i, j], 0.99)

    def test_comparar_segmentos_encontra_lag_global(self):
        origem = criar_ensaio("100kgA.csv", deslocamento_s=0.0)
        deslocada = criar_ensaio("100kgB.csv", deslocamento_s=8.0)

        inicios_a, inicios_b, matriz = comum.comparar_segmentos(origem, deslocada)
        i, j = np.unravel_index(int(np.argmax(matriz)), matriz.shape)
        lag = inicios_b[j] - inicios_a[i]

        self.assertAlmostEqual(lag, 8.0, delta=0.3)
        self.assertGreater(matriz[i, j], 0.99)

    def test_alinhar_pico_recupera_lag(self):
        origem = criar_ensaio("100kgA.csv", deslocamento_s=0.0)
        deslocada = criar_ensaio("100kgB.csv", deslocamento_s=8.0)

        resultado = comum.alinhar_pico(origem, deslocada)

        self.assertAlmostEqual(resultado["t_pico_a_s"], 20.0, delta=0.2)
        self.assertAlmostEqual(resultado["lag_s"], 8.0, delta=0.3)
        self.assertGreater(resultado["correlacao"], 0.99)


class TestPicoInicial(unittest.TestCase):
    def test_localiza_pico_inicial_antes_do_pico_global(self):
        tempo = np.arange(0.0, 60.0 + 1e-9, comum.PASSO_GRADE_S)
        corrente = (
            5.0
            + 2.0 * np.exp(-((tempo - 1.25) ** 2) / 0.02)
            + 3.0 * np.exp(-((tempo - 20.0) ** 2) / 8.0)
        )
        ensaio = comum.Ensaio(
            Path("220kgTeste.csv"), "220kgTeste.csv", 220, tempo, corrente
        )

        t_pico = comum.localizar_pico_inicial(ensaio)

        self.assertAlmostEqual(t_pico, 1.25, delta=0.1)

    def test_localiza_pico_inicial_ignora_evento_antes_da_partida(self):
        tempo = np.arange(0.0, 60.0 + 1e-9, comum.PASSO_GRADE_S)
        corrente = (
            5.0
            + 10.0 * np.exp(-((tempo - 0.2) ** 2) / 0.01)
            + 2.0 * np.exp(-((tempo - 1.25) ** 2) / 0.02)
            + 3.0 * np.exp(-((tempo - 20.0) ** 2) / 8.0)
        )
        ensaio = comum.Ensaio(
            Path("220kgTeste.csv"), "220kgTeste.csv", 220, tempo, corrente
        )

        t_pico = comum.localizar_pico_inicial(ensaio)

        self.assertAlmostEqual(t_pico, 1.25, delta=0.1)

    def test_localiza_pico_inicial_usa_maximo_da_faixa_sem_maximo_local(self):
        tempo = np.arange(0.0, 60.0 + 1e-9, comum.PASSO_GRADE_S)
        corrente = 1.0 + 0.1 * tempo
        ensaio = comum.Ensaio(
            Path("220kgTeste.csv"), "220kgTeste.csv", 220, tempo, corrente
        )

        t_pico = comum.localizar_pico_inicial(ensaio)

        self.assertAlmostEqual(t_pico, 5.0, delta=0.1)


class TestSimilaridadeInicial(unittest.TestCase):
    def test_series_iguais_tem_correlacao_um_e_diferentes_menor(self):
        a = criar_ensaio("100kgA.csv", deslocamento_s=0.0, pico_s=20.0)
        b = criar_ensaio("100kgB.csv", deslocamento_s=0.0, pico_s=20.0)
        c = criar_ensaio("200kgC.csv", deslocamento_s=0.0, pico_s=3.0)

        matriz = comum.matriz_similaridade_inicial([a, b, c])

        self.assertAlmostEqual(matriz[0, 1], 1.0, places=6)
        self.assertAlmostEqual(matriz[0, 0], 1.0, places=6)
        self.assertLess(matriz[0, 2], matriz[0, 1])


if __name__ == "__main__":
    unittest.main()
