import tempfile
import unittest
from pathlib import Path

from coffehumi.config import (
    DATASETS,
    RAIZ,
    criar_parser,
    obter_dataset,
    pasta_saida,
)


class TestConfig(unittest.TestCase):
    def test_datasets_keys_and_paths(self):
        self.assertEqual(
            sorted(DATASETS), ["grao-bico", "pedra-molhada", "pedra-seca"]
        )
        self.assertEqual(
            DATASETS["pedra-seca"].pasta, RAIZ / "medidas-pedras-secas"
        )
        self.assertEqual(
            DATASETS["pedra-molhada"].pasta, RAIZ / "medidas-pedras-molhadas"
        )
        self.assertEqual(
            DATASETS["grao-bico"].pasta, RAIZ / "medidas-grao-bico"
        )

    def test_dataset_desconhecido(self):
        with self.assertRaises(SystemExit) as ctx:
            obter_dataset("nao-existe")
        self.assertIn("nao-existe", str(ctx.exception))

    def test_cfg_grao_bico(self):
        cfg = obter_dataset("grao-bico")
        self.assertEqual(cfg.material, "Grão de Bico")
        self.assertEqual(cfg.sufixo, "grao-bico")
        self.assertEqual(cfg.rotulo, "Grão de Bico")
        self.assertIsNone(cfg.condicao)

    def test_parser_com_par(self):
        parser = criar_parser("teste", precisa_par=True)
        args = parser.parse_args(
            ["--dataset", "grao-bico", "--par", "A.csv", "B.csv"]
        )
        self.assertEqual(args.dataset, "grao-bico")
        self.assertEqual(args.par, ["A.csv", "B.csv"])

    def test_pasta_saida_cria_diretorio(self):
        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / "saida"
            resultado = pasta_saida(obter_dataset("grao-bico"), destino)
            self.assertEqual(resultado, destino)
            self.assertTrue(destino.is_dir())


if __name__ == "__main__":
    unittest.main()
