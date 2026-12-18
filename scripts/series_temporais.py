from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coffehumi.analises.series_temporais import calcular_medias_por_peso
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.dados import carregar_ensaios
from coffehumi.graficos import salvar_figura


def main() -> None:
    args = criar_parser("Series temporais da media por peso.").parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)
    ensaios = carregar_ensaios(cfg.pasta)

    medias = calcular_medias_por_peso(ensaios)
    fig, ax = plt.subplots(figsize=(11, 6))
    cores = plt.cm.viridis(np.linspace(0.0, 0.92, max(len(medias), 2)))

    for cor, (peso, dados_peso) in zip(cores, medias.items()):
        rotulo = f"{peso} kg (n={dados_peso['n']})"
        ax.plot(dados_peso["grade"], dados_peso["media"], color=cor,
                linewidth=2.0, label=rotulo)

    ax.set_title(f"Series temporais da corrente - {cfg.rotulo} (media por kg)")
    ax.set_xlabel("Tempo decorrido (s)")
    ax.set_ylabel("Corrente (A)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Peso", ncol=2, fontsize=9)
    fig.tight_layout()
    salvar_figura(fig, destino / f"series-temporais-media-{cfg.sufixo}.png")


if __name__ == "__main__":
    main()
