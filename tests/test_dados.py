import tempfile
import unittest
from pathlib import Path

import numpy as np

from coffehumi.dados import (
    Ensaio,
    agrupar_por_peso,
    carregar_ensaio,
    extrair_peso,
    listar_arquivos,
    rotulos_ensaios,
    selecionar_par,
)


def criar_ensaio(nome: str, peso: int) -> Ensaio:
    return Ensaio(
        caminho=Path(nome),
        nome=nome,
        peso=peso,
        tempo_s=np.array([0.0, 1.0]),
        corrente=np.array([1.0, 2.0]),
    )


class TestDados(unittest.TestCase):
    def test_extrair_peso(self):
        self.assertEqual(extrair_peso("220kgPedraMolhada(2).csv"), 220)
        self.assertIsNone(extrair_peso("resultado.csv"))

    def test_listar_arquivos_ignora_sem_peso_e_ordena(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            for nome in ("resultado.csv", "100kgB(2).csv", "100kgA.csv"):
                (pasta / nome).write_text("Tempo,Corrente\n", encoding="utf-8")
            nomes = [caminho.name for caminho in listar_arquivos(pasta)]
            self.assertEqual(nomes, ["100kgA.csv", "100kgB(2).csv"])

    def test_carregar_ensaio_parseia_tempo_e_peso(self):
        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "220kgPedraMolhada.csv"
            caminho.write_text(
                "Tempo,Corrente\n00:00:01.000,5.0\n00:00:02.500,6.5\n",
                encoding="utf-8",
            )
            ensaio = carregar_ensaio(caminho)
            self.assertEqual(ensaio.nome, "220kgPedraMolhada.csv")
            self.assertEqual(ensaio.peso, 220)
            np.testing.assert_allclose(ensaio.tempo_s, [0.0, 1.5])
            np.testing.assert_allclose(ensaio.corrente, [5.0, 6.5])

    def test_agrupar_por_peso(self):
        a = criar_ensaio("0kgA.csv", 0)
        b = criar_ensaio("100kgA.csv", 100)
        c = criar_ensaio("100kgB.csv", 100)
        grupos = agrupar_por_peso([a, b, c])
        self.assertEqual(set(grupos), {0, 100})
        self.assertEqual(grupos[0], [a])
        self.assertEqual(grupos[100], [b, c])

    def test_selecionar_par_escolhe_maior_peso_com_duas_repeticoes(self):
        ensaios = [
            criar_ensaio("0kgA.csv", 0),
            criar_ensaio("0kgB.csv", 0),
            criar_ensaio("100kgA.csv", 100),
            criar_ensaio("100kgB.csv", 100),
            criar_ensaio("200kgA.csv", 200),
        ]
        a, b = selecionar_par(ensaios)
        self.assertEqual((a.nome, b.nome), ("100kgA.csv", "100kgB.csv"))

    def test_selecionar_par_sem_par_automatico_menciona_flag(self):
        ensaios = [
            criar_ensaio("0kgA.csv", 0),
            criar_ensaio("100kgA.csv", 100),
        ]
        with self.assertRaises(ValueError) as ctx:
            selecionar_par(ensaios)
        self.assertIn("--par", str(ctx.exception))

    def test_rotulos_ensaios(self):
        ensaios = [
            criar_ensaio("0kgA.csv", 0),
            criar_ensaio("100kgA.csv", 100),
            criar_ensaio("100kgB.csv", 100),
        ]
        self.assertEqual(
            rotulos_ensaios(ensaios),
            ["vazio #1", "100 kg #1", "100 kg #2"],
        )


if __name__ == "__main__":
    unittest.main()
