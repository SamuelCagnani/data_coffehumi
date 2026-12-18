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

from coffehumi.analises.dtw_series import calcular_dtw_series
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.dados import carregar_ensaios, rotulo_peso
from coffehumi.graficos import salvar_figura
from coffehumi.series import medias_janela_comum

CUSTO = "l1"
MAX_COLUNAS = 3


def figura_diferencas(
    pares, medias, grade, caminhos, destino: Path, titulo: str
) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    cores = plt.cm.viridis(np.linspace(0.0, 0.9, max(len(pares), 2)))

    for cor, (a, b) in zip(cores, pares):
        caminho = caminhos[(a, b)]
        i_idx = np.array([i for i, _ in caminho])
        j_idx = np.array([j for _, j in caminho])
        diferenca = medias[a][i_idx] - medias[b][j_idx]
        eixo_x = grade[i_idx]
        rotulo = f"{rotulo_peso(a)} - {rotulo_peso(b)}"
        ax.plot(eixo_x, diferenca, color=cor, linewidth=1.8, label=rotulo)
        print(
            f"  {rotulo:>16} | dif. alinhada media {np.mean(diferenca):+5.2f} A | "
            f"faixa {np.min(diferenca):+5.2f} a {np.max(diferenca):+5.2f} A"
        )

    ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--", alpha=0.7)
    ax.set_title(f"Diferencas alinhadas por DTW - {titulo}")
    ax.set_xlabel("Tempo decorrido (s)")
    ax.set_ylabel("Diferenca de corrente (A)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Par (DTW)", ncol=2, fontsize=9)
    fig.tight_layout()
    salvar_figura(fig, destino)


def figura_alinhamento(
    pares, medias, grade, caminhos, destino: Path, titulo: str
) -> None:
    n = len(pares)
    ncols = min(MAX_COLUNAS, max(n, 1))
    nrows = math.ceil(n / ncols)
    fig, eixos = plt.subplots(
        nrows, ncols, figsize=(4.0 * ncols, 3.0 * nrows), sharex=True, sharey=True
    )
    eixos = np.atleast_1d(eixos).ravel()

    for ax, (a, b) in zip(eixos, pares):
        caminho = caminhos[(a, b)]
        ax.plot(grade, medias[a], color="#1f77b4", linewidth=2.0)
        ax.plot(grade, medias[b], color="#ff7f0e", linewidth=2.0)
        for i, j in caminho:
            ax.plot(
                [grade[i], grade[j]],
                [medias[a][i], medias[b][j]],
                color="gray",
                linewidth=0.5,
                alpha=0.4,
                zorder=0,
            )
        ax.set_title(f"{rotulo_peso(a)} - {rotulo_peso(b)}", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.3)

    for ax in eixos[n:]:
        ax.axis("off")
    for ax in eixos[-ncols:]:
        ax.set_xlabel("Tempo decorrido (s)")
    for i, ax in enumerate(eixos[:n]):
        if i % ncols == 0:
            ax.set_ylabel("Corrente (A)")

    fig.suptitle(
        f"Alinhamento DTW das series medias - {titulo}", fontsize=13
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color="#1f77b4", lw=2.0, label="serie A (peso maior)"),
            Line2D([0], [0], color="#ff7f0e", lw=2.0, label="serie B (peso menor)"),
            Line2D([0], [0], color="gray", lw=1.0, alpha=0.6, label="caminho DTW"),
        ],
        loc="lower center",
        ncol=3,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    salvar_figura(fig, destino)


def figura_distancias(pares, distancias, destino: Path, titulo: str) -> None:
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(pares)), 5))
    rotulos = [f"{rotulo_peso(a)} - {rotulo_peso(b)}" for a, b in pares]
    valores = [distancias[p] for p in pares]
    posicoes = np.arange(len(pares))
    cores = plt.cm.viridis(np.linspace(0.0, 0.9, max(len(pares), 2)))

    barras = ax.bar(posicoes, valores, color=cores, width=0.65)
    ax.bar_label(barras, fmt="%.3f", fontsize=9, padding=2)
    ax.set_xticks(posicoes)
    ax.set_xticklabels(rotulos, rotation=30, ha="right", fontsize=9)
    ax.set_title(f"Distancia DTW normalizada por par - {titulo}")
    ax.set_ylabel("Distancia DTW media por passo (A)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    salvar_figura(fig, destino)


def main() -> None:
    args = criar_parser("DTW entre series medias por peso.").parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)
    ensaios = carregar_ensaios(cfg.pasta)

    grade, medias, janela = medias_janela_comum(ensaios)
    print(f"Pasta analisada : {cfg.pasta}")
    print(f"Arquivos lidos  : {len(ensaios)} | Pesos: {sorted(medias)}")
    print(f"Janela comum    : 0 a {janela:.1f} s ({grade.size} pontos)")
    print(f"Custo local DTW : {CUSTO}")
    print("-" * 60)

    resultado = calcular_dtw_series(cfg, medias, custo=CUSTO)
    pares = resultado["pares"]
    if not pares:
        raise SystemExit(
            f"Nenhum par de pesos para comparar em {cfg.id}: pesos={sorted(medias)}."
        )
    caminhos = resultado["caminhos"]
    distancias = resultado["distancias"]

    for a, b in pares:
        caminho = caminhos[(a, b)]
        distancia = distancias[(a, b)]
        print(
            f"  {rotulo_peso(a):>7} - {rotulo_peso(b):<7} | "
            f"distancia DTW {distancia:5.3f} A | passos {len(caminho)}"
        )
    print("-" * 60)

    destino_dif = destino / f"dtw-diferencas-{cfg.sufixo}.png"
    destino_ali = destino / f"dtw-alinhamento-{cfg.sufixo}.png"
    destino_dis = destino / f"dtw-distancias-{cfg.sufixo}.png"

    figura_diferencas(
        pares, medias, grade, caminhos, destino_dif, cfg.rotulo
    )
    figura_alinhamento(
        pares, medias, grade, caminhos, destino_ali, cfg.rotulo
    )
    figura_distancias(pares, distancias, destino_dis, cfg.rotulo)

    print(f"Figuras salvas em:\n  {destino_dif}\n  {destino_ali}\n  {destino_dis}")


if __name__ == "__main__":
    main()
