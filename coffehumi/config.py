from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DatasetConfig:
    id: str
    pasta: Path
    material: str
    condicao: str | None
    sufixo: str
    rotulo: str
    par_padrao: tuple[str, str] | None = None
    pares_diferenca: tuple[tuple[int, int], ...] | None = None


DATASETS: dict[str, DatasetConfig] = {
    "pedra-seca": DatasetConfig(
        "pedra-seca",
        RAIZ / "medidas-pedras-secas",
        "Pedra",
        "Seca",
        "pedra-seca",
        "Pedra Seca",
        None,
        ((100, 0), (200, 0), (200, 100)),
    ),
    "pedra-molhada": DatasetConfig(
        "pedra-molhada",
        RAIZ / "medidas-pedras-molhadas",
        "Pedra",
        "Molhada",
        "pedra-molhada",
        "Pedra Molhada",
        ("360kgPedraMolhada.csv", "360kgPedraMolhada(2).csv"),
        None,
    ),
    "grao-bico": DatasetConfig(
        "grao-bico",
        RAIZ / "medidas-grao-bico",
        "Grão de Bico",
        None,
        "grao-bico",
        "Grão de Bico",
        None,
        None,
    ),
}


def obter_dataset(chave: str) -> DatasetConfig:
    try:
        return DATASETS[chave]
    except KeyError as erro:
        opcoes = ", ".join(sorted(DATASETS))
        raise SystemExit(f"Dataset desconhecido: '{chave}'. Opcoes: {opcoes}.") from erro


def criar_parser(descricao: str, precisa_par: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descricao)
    parser.add_argument("--dataset", default="pedra-molhada", choices=sorted(DATASETS))
    parser.add_argument("--saida", type=Path, default=None)
    if precisa_par:
        parser.add_argument("--par", nargs=2, metavar=("A", "B"), default=None)
    return parser


def pasta_saida(config: DatasetConfig, saida: Path | None = None) -> Path:
    destino = Path(saida) if saida is not None else RAIZ / "resultados" / config.id
    destino.mkdir(parents=True, exist_ok=True)
    return destino
