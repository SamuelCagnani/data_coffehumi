from __future__ import annotations

import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from coffehumi.analises.comparativo_media_primeiro import calcular_series
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.dados import carregar_ensaios, rotulo_peso
from coffehumi.graficos import salvar_figura

MAX_COLUNAS = 4


def main() -> None:
    args = criar_parser(
        "Comparativo media por segundo vs primeiro valor."
    ).parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)
    ensaios = carregar_ensaios(cfg.pasta)

    series = calcular_series(ensaios)
    pesos = sorted(series)
    if not pesos:
        raise SystemExit("Nenhum ensaio com peso reconhecivel no nome.")

    print(f"Dataset analisado : {cfg.rotulo}")
    print(f"Arquivos lidos    : {len(ensaios)} | Pesos: {pesos}")
    print("-" * 60)

    n = len(pesos)
    ncols = min(MAX_COLUNAS, n)
    nrows = math.ceil(n / ncols)
    fig, eixos = plt.subplots(
        nrows,
        ncols,
        figsize=(3.4 * ncols, 2.8 * nrows),
        sharex=False,
        sharey=True,
    )
    eixos = np.atleast_1d(eixos).ravel()

    for ax, peso in zip(eixos, pesos):
        dados_peso = series[peso]
        grade = dados_peso["grade"]
        media = dados_peso["media"]
        primeiro = dados_peso["primeiro"]
        diferenca = media - primeiro

        ax.plot(grade, media, color="#1f77b4", linewidth=2.0)
        ax.plot(grade, primeiro, color="#d62728", linewidth=1.6, linestyle="--")
        ax.set_title(f"{rotulo_peso(peso)} (n={dados_peso['n']})", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)

        print(
            f"  {rotulo_peso(peso):>7} | {dados_peso['n']} ensaio(s) | "
            f"|media-primeiro| medio {np.nanmean(np.abs(diferenca)):4.3f} A | "
            f"p95 {np.nanquantile(np.abs(diferenca), 0.95):4.3f} A | "
            f"max {np.nanmax(np.abs(diferenca)):4.3f} A | "
            f"seg0 media {media[0]:4.2f} vs primeiro {primeiro[0]:4.2f} A"
        )

    for ax in eixos[n:]:
        ax.axis("off")

    for ax in eixos[-ncols:]:
        ax.set_xlabel("Tempo (s)")
    for i, ax in enumerate(eixos[:n]):
        if i % ncols == 0:
            ax.set_ylabel("Corrente (A)")

    fig.suptitle(
        f"Comparativo media por segundo vs primeiro valor - {cfg.rotulo}",
        fontsize=13,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color="#1f77b4", lw=2.0, label="media por segundo"),
            Line2D(
                [0],
                [0],
                color="#d62728",
                lw=1.6,
                ls="--",
                label="primeiro valor do segundo",
            ),
        ],
        loc="lower center",
        ncol=2,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))

    caminho = destino / f"comparativo-media-primeiro-{cfg.sufixo}.png"
    salvar_figura(fig, caminho)
    print("-" * 60)
    print(f"Grafico salvo em : {caminho}")


if __name__ == "__main__":
    main()
