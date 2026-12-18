from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from coffehumi import graficos


class TestGraficos(unittest.TestCase):
    def test_salvar_csv_cria_diretorio(self):
        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "sub" / "saida.csv"
            graficos.salvar_csv(pd.DataFrame({"x": [1.0]}), caminho)
            self.assertTrue(caminho.exists())

    def test_plotar_heatmap_salva_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "heat.png"
            graficos.plotar_heatmap(np.eye(2), ["A", "B"], caminho, "Teste", rotulo_cor="Cor")
            self.assertTrue(caminho.exists())
            self.assertGreater(caminho.stat().st_size, 0)

    def test_salvar_figura_salva_png(self):
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "sub" / "figura.png"
            fig, ax = plt.subplots()
            ax.plot([0.0, 1.0], [0.0, 1.0])
            graficos.salvar_figura(fig, caminho)
            self.assertTrue(caminho.exists())
            self.assertGreater(caminho.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
