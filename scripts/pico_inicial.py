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
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from coffehumi.analises.pico_inicial import (
    JANELA_S,
    calcular_matrizes,
    matriz_com_rotulos,
    tabela_picos,
)
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.dados import carregar_ensaios, rotulos_ensaios
from coffehumi.graficos import plotar_heatmap, salvar_csv, salvar_figura
from coffehumi.series import PASSO_GRADE_S, criar_grade

COR_MEDIA = "#111111"


def plotar_recortes(
    recortes: list[dict],
    caminho: Path,
    titulo: str,
) -> None:
    tempos = criar_grade(0.0, JANELA_S)
    pesos = np.array(
        [recorte["ensaio"].peso for recorte in recortes], dtype=float
    )
    norm = Normalize(vmin=float(pesos.min()), vmax=float(pesos.max()))
    cmap = plt.get_cmap("viridis")

    fig, eixos = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    for recorte, peso in zip(recortes, pesos):
        cor = cmap(norm(peso))
        eixos[0].plot(
            tempos,
            recorte["serie_bruta"],
            color=cor,
            linewidth=1.0,
            alpha=0.45,
        )
        eixos[1].plot(
            tempos,
            recorte["serie_normalizada"],
            color=cor,
            linewidth=1.0,
            alpha=0.45,
        )

    brutas = np.vstack([recorte["serie_bruta"] for recorte in recortes])
    normalizadas = np.vstack(
        [recorte["serie_normalizada"] for recorte in recortes]
    )

    eixos[0].plot(
        tempos,
        brutas.mean(axis=0),
        color=COR_MEDIA,
        linewidth=2.4,
        linestyle="--",
        label="Media dos recortes",
    )
    eixos[1].plot(
        tempos,
        normalizadas.mean(axis=0),
        color=COR_MEDIA,
        linewidth=2.4,
        linestyle="--",
        label="Media dos recortes",
    )

    eixos[0].set_title("Recortes crus do pico inicial")
    eixos[0].set_ylabel("Corrente (A)")
    eixos[1].set_title("Recortes normalizados (z-score)")
    eixos[1].set_ylabel("Corrente normalizada")
    eixos[1].set_xlabel("Tempo dentro do recorte (s)")

    for eixo in eixos:
        eixo.grid(True, linestyle="--", alpha=0.3)
        eixo.legend(fontsize=9, loc="upper right")

    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=eixos,
        orientation="vertical",
        fraction=0.025,
        pad=0.02,
        label="Peso (kg)",
    )
    fig.suptitle(
        f"Recortes de {JANELA_S:.0f} s em torno do pico inicial - {titulo}",
        fontsize=13,
    )
    salvar_figura(fig, caminho, bbox_inches="tight")


def imprimir_resumo(
    pares: pd.DataFrame,
    recortes: list[dict],
    caminho_matriz: Path,
    caminho_recortes: Path,
) -> None:
    print("\nPares mais similares")
    for linha in pares.sort_values("similaridade", ascending=False).head(5).itertuples():
        print(
            f"  {linha.similaridade:.3f} | {linha.ensaio_a} x {linha.ensaio_b} "
            f"| DTW = {linha.distancia_dtw:.3f}"
        )

    print("\nPares menos similares")
    for linha in pares.sort_values("similaridade").head(5).itertuples():
        print(
            f"  {linha.similaridade:.3f} | {linha.ensaio_a} x {linha.ensaio_b} "
            f"| DTW = {linha.distancia_dtw:.3f}"
        )

    medias = pd.concat(
        [
            pares[["ensaio_a", "similaridade"]].rename(
                columns={"ensaio_a": "ensaio"}
            ),
            pares[["ensaio_b", "similaridade"]].rename(
                columns={"ensaio_b": "ensaio"}
            ),
        ]
    ).groupby("ensaio")["similaridade"].mean()

    print("\nSeries mais atipicas (menor similaridade media)")
    for nome, media in medias.sort_values().head(3).items():
        print(f"  {media:.3f} | {nome}")

    print("\nPicos iniciais localizados")
    for recorte in recortes:
        print(
            f"  {recorte['ensaio'].nome:32} t = {recorte['t_pico_s']:5.2f} s "
            f"| I = {recorte['corrente_pico_a']:4.1f} A "
            f"| recorte {recorte['inicio_s']:.2f}-{recorte['fim_s']:.2f} s"
        )

    print(f"\nMatriz DTW : {caminho_matriz}")
    print(f"Recortes   : {caminho_recortes}")


def main() -> None:
    args = criar_parser("DTW todos-contra-todos do pico inicial.").parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)
    ensaios = carregar_ensaios(cfg.pasta)

    resultado = calcular_matrizes(ensaios)
    pares = resultado["pares"]
    recortes = resultado["recortes"]

    arq_picos = destino / f"picos-iniciais-{cfg.sufixo}.csv"
    arq_pares = destino / f"pares-dtw-{cfg.sufixo}.csv"
    arq_distancias = destino / f"matriz-distancias-{cfg.sufixo}.csv"
    arq_similaridades = destino / f"matriz-similaridade-{cfg.sufixo}.csv"
    arq_matriz = destino / f"dtw-pico-inicial-matriz-{cfg.sufixo}.png"
    arq_recortes = destino / f"dtw-pico-inicial-recortes-{cfg.sufixo}.png"

    salvar_csv(tabela_picos(recortes), arq_picos)
    salvar_csv(pares, arq_pares)
    salvar_csv(
        matriz_com_rotulos(resultado["distancias"], ensaios),
        arq_distancias,
        index=True,
    )
    salvar_csv(
        matriz_com_rotulos(resultado["similaridades"], ensaios),
        arq_similaridades,
        index=True,
    )

    similaridades = resultado["similaridades"]
    plotar_heatmap(
        similaridades,
        rotulos_ensaios(ensaios),
        arq_matriz,
        f"Similaridade DTW do pico inicial ({JANELA_S:.0f} s) - {cfg.rotulo}",
        rotulo_cor="Similaridade DTW (1 = identico)",
        vmin=float(np.min(similaridades)),
        vmax=1.0,
        formato=".3f",
    )
    plotar_recortes(recortes, arq_recortes, cfg.rotulo)

    print("=" * 74)
    print(f"DTW todos-contra-todos do pico inicial - {cfg.rotulo}")
    print("=" * 74)
    print(f"Ensaios          : {len(ensaios)}")
    print(f"Pares comparados : {len(pares)}")
    print(f"Janela do recorte: {JANELA_S:.0f} s")
    print(f"Normalizacao     : z-score por recorte")
    print(f"Passo da grade   : {PASSO_GRADE_S:.2f} s")

    imprimir_resumo(pares, recortes, arq_matriz, arq_recortes)

    print("\nCSVs gerados")
    print(f"  Picos        : {arq_picos}")
    print(f"  Pares        : {arq_pares}")
    print(f"  Distancias   : {arq_distancias}")
    print(f"  Similaridades: {arq_similaridades}")
    print("\nConcluido.")


if __name__ == "__main__":
    main()
