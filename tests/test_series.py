from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from coffehumi import dados, series


def criar_ensaio(
    nome: str = "100kgA.csv",
    peso: int = 100,
    duracao_s: float = 70.0,
    deslocamento_s: float = 0.0,
    pico_s: float = 20.0,
):
    tempo = np.arange(0.0, duracao_s + 1e-9, series.PASSO_GRADE_S)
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
    return dados.Ensaio(Path(nome), nome, peso, tempo, corrente)


class TestCorrelacao(unittest.TestCase):
    def test_correlacao_identica(self):
        sinal = np.sin(np.linspace(0.0, 10.0, 101))
        self.assertAlmostEqual(series.correlacao_pearson(sinal, sinal), 1.0, places=6)

    def test_janela_plana_nao_gera_nan(self):
        tempo = np.arange(0.0, 30.0 + 1e-9, series.PASSO_GRADE_S)
        ensaio = dados.Ensaio(
            Path("100kgPlano.csv"),
            "100kgPlano.csv",
            100,
            tempo,
            np.full_like(tempo, 5.0),
        )
        inicios, janelas = series.normalizar_janelas(ensaio)
        self.assertGreater(len(inicios), 0)
        self.assertTrue(np.all(np.isfinite(janelas)))
        np.testing.assert_allclose(janelas, 0.0)


class TestSegmentos(unittest.TestCase):
    def test_comparar_segmentos_encontra_lag(self):
        origem = criar_ensaio(deslocamento_s=0.0)
        deslocada = criar_ensaio("100kgB.csv", deslocamento_s=8.0)
        inicios_a, inicios_b, matriz = series.comparar_segmentos(origem, deslocada)
        i, j = np.unravel_index(int(np.argmax(matriz)), matriz.shape)
        self.assertAlmostEqual(inicios_b[j] - inicios_a[i], 8.0, delta=0.3)

    def test_alinhar_pico_recupera_lag(self):
        origem = criar_ensaio(deslocamento_s=0.0)
        deslocada = criar_ensaio("100kgB.csv", deslocamento_s=8.0)
        resultado = series.alinhar_pico(origem, deslocada)
        self.assertAlmostEqual(resultado["t_pico_a_s"], 20.0, delta=0.2)
        self.assertAlmostEqual(resultado["lag_s"], 8.0, delta=0.3)
        self.assertGreater(resultado["correlacao"], 0.99)


class TestPicoInicial(unittest.TestCase):
    def test_localiza_pico_inicial(self):
        tempo = np.arange(0.0, 60.0 + 1e-9, series.PASSO_GRADE_S)
        corrente = (
            5.0
            + 2.0 * np.exp(-((tempo - 1.25) ** 2) / 0.02)
            + 3.0 * np.exp(-((tempo - 20.0) ** 2) / 8.0)
        )
        ensaio = dados.Ensaio(
            Path("220kgTeste.csv"), "220kgTeste.csv", 220, tempo, corrente
        )
        self.assertAlmostEqual(series.localizar_pico_inicial(ensaio), 1.25, delta=0.1)

    def test_ignora_evento_antes_da_partida(self):
        tempo = np.arange(0.0, 60.0 + 1e-9, series.PASSO_GRADE_S)
        corrente = (
            5.0
            + 10.0 * np.exp(-((tempo - 0.2) ** 2) / 0.01)
            + 2.0 * np.exp(-((tempo - 1.25) ** 2) / 0.02)
            + 3.0 * np.exp(-((tempo - 20.0) ** 2) / 8.0)
        )
        ensaio = dados.Ensaio(
            Path("220kgTeste.csv"), "220kgTeste.csv", 220, tempo, corrente
        )
        self.assertAlmostEqual(series.localizar_pico_inicial(ensaio), 1.25, delta=0.1)

    def test_usa_maximo_da_faixa_sem_maximo_local(self):
        tempo = np.arange(0.0, 60.0 + 1e-9, series.PASSO_GRADE_S)
        corrente = 1.0 + 0.1 * tempo
        ensaio = dados.Ensaio(
            Path("220kgTeste.csv"), "220kgTeste.csv", 220, tempo, corrente
        )
        self.assertAlmostEqual(series.localizar_pico_inicial(ensaio), 5.0, delta=0.1)


class TestSimilaridadeInicial(unittest.TestCase):
    def test_series_iguais_tem_correlacao_um_e_diferentes_menor(self):
        a = criar_ensaio("100kgA.csv", deslocamento_s=0.0, pico_s=20.0)
        b = criar_ensaio("100kgB.csv", deslocamento_s=0.0, pico_s=20.0)
        c = criar_ensaio("200kgC.csv", deslocamento_s=0.0, pico_s=3.0)
        matriz = series.matriz_similaridade_inicial([a, b, c])
        self.assertAlmostEqual(matriz[0, 1], 1.0, places=6)
        self.assertAlmostEqual(matriz[0, 0], 1.0, places=6)
        self.assertLess(matriz[0, 2], matriz[0, 1])


class TestMediasJanelaComum(unittest.TestCase):
    def test_medias_janela_comum(self):
        a = criar_ensaio(duracao_s=70.0)
        b = criar_ensaio("100kgB.csv", duracao_s=70.0)
        c = criar_ensaio("200kgA.csv", 200, duracao_s=50.0)
        grade, medias, janela = series.medias_janela_comum([a, b, c])
        self.assertAlmostEqual(janela, 50.0)
        self.assertEqual(sorted(medias), [100, 200])
        self.assertEqual(medias[100].shape, grade.shape)
        self.assertLess(grade[-1], janela)


if __name__ == "__main__":
    unittest.main()
