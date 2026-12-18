from __future__ import annotations

import unittest

import numpy as np

from coffehumi import dtw


class TestDtw(unittest.TestCase):
    def test_dtw_numpy_series_iguais(self):
        a = np.sin(np.linspace(0.0, 6.0, 61))
        custo, distancia, caminho = dtw.dtw_numpy(a, a)
        self.assertAlmostEqual(custo, 0.0)
        self.assertAlmostEqual(distancia, 0.0)
        self.assertEqual(caminho[0], (0, 0))
        self.assertEqual(caminho[-1], (60, 60))

    def test_dtw_numpy_vazias_falham(self):
        with self.assertRaises(ValueError):
            dtw.dtw_numpy(np.array([]), np.array([1.0]))
        with self.assertRaises(ValueError):
            dtw.dtw_numpy(np.array([1.0]), np.array([]))

    def test_tslearn_simetrico_e_zero_para_iguais(self):
        a = np.sin(np.linspace(0.0, 6.0, 61))
        b = np.sin(np.linspace(0.0, 6.0, 61) + 0.4)
        self.assertAlmostEqual(dtw.distancia_dtw(a, a), 0.0, places=9)
        self.assertAlmostEqual(dtw.distancia_dtw(a, b), dtw.distancia_dtw(b, a), places=9)
        self.assertGreater(dtw.distancia_dtw(a, b), 0.0)

    def test_caminho_dtw_extremos(self):
        caminho = dtw.caminho_dtw(
            np.array([1.0, 2.0, 3.0, 4.0]),
            np.array([1.0, 2.0, 2.5, 3.5, 4.0]),
        )
        self.assertEqual(caminho[0], (0, 0))
        self.assertEqual(caminho[-1], (3, 4))

    def test_similaridade(self):
        self.assertAlmostEqual(dtw.distancia_para_similaridade(0.0, 101), 1.0)
        self.assertAlmostEqual(dtw.distancia_para_similaridade(999.0, 101), 0.0)
        self.assertEqual(dtw.distancia_para_similaridade(1.0, 0), 0.0)


if __name__ == "__main__":
    unittest.main()
