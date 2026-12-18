#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Janela deslizante com correlacao de Pearson - Pedra Molhada.

Replica a ideia de dtw-janelas.py trocando o DTW pela correlacao de Pearson.
Para cada tamanho de janela (3, 5, 7 e 10 s), desliza uma janela ao longo
das duas series com passo de 0,25 s e compara as janelas de A e B que comecam
no mesmo instante. Cada janela e normalizada por z-score e a similaridade e
a correlacao de Pearson entre as duas curvas.

Par analisado:
    360kgPedraMolhada.csv  x  360kgPedraMolhada(2).csv

Saidas geradas nesta pasta:
    detalhes/detalhe-3s.csv ... detalhe-10s.csv
    janela-deslizante-pearson-resumo-molhada.csv
    janela-deslizante-pearson-series-molhada.png
    janela-deslizante-pearson-timeline-molhada.png
    janela-deslizante-pearson-resumo-molhada.png
    janela-deslizante-pearson-mapa-molhada.png
    janela-deslizante-pearson-exemplo-correlacao-molhada.png

Como executar:
    .venv/bin/python medidas-molhadas/janela-deslizante-pearson/janela-deslizante-pearson.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

PASTA_ANALISE = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA_ANALISE.parent))

import comum

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PASTA = comum.PASTA_PADRAO
ARQUIVO_A = "360kgPedraMolhada.csv"
ARQUIVO_B = "360kgPedraMolhada(2).csv"
JANELAS_S = (3.0, 5.0, 7.0, 10.0)
PASSO_S = comum.PASSO_DESLIZAMENTO_S
SUFIXO = comum.sufixo_figura(PASTA)
PASTA_DETALHE = PASTA_ANALISE / "detalhes"
ARQ_RESUMO_CSV = (
    PASTA_ANALISE / f"janela-deslizante-pearson-resumo-{SUFIXO}.csv"
)
COR_A = "#0f4c5c"
COR_B = "#c8553d"
CMAP_CORR = "RdYlGn"


def limites_correlacao(valores: np.ndarray) -> tuple[float, float]:
    valores = np.asarray(valores, dtype=float)
    valores = valores[np.isfinite(valores)]
    minimo = float(np.min(valores))
    folga = max(0.01, 0.05 * (1.0 - minimo))
    return max(-1.0, minimo - folga), 1.0


def comparar_mesmo_instante(
    ensaio_a: comum.Ensaio,
    ensaio_b: comum.Ensaio,
    janela_s: float,
    passo_s: float = PASSO_S,
) -> pd.DataFrame:
    duracao_comum = min(ensaio_a.duracao_s, ensaio_b.duracao_s)
    if duracao_comum < janela_s:
        raise ValueError(
            f"Duracao comum ({duracao_comum:.2f} s) menor que a janela "
            f"de {janela_s:.1f} s."
        )

    grade = comum.criar_grade(0.0, janela_s)
    ultimo_inicio = duracao_comum - janela_s
    inicios = np.arange(0.0, ultimo_inicio + 1e-9, passo_s)
    inicios = inicios[inicios <= ultimo_inicio + 1e-9]

    linhas: list[dict] = []
    for inicio in inicios:
        janela_a = comum.interpolar_na_grade(ensaio_a, grade + inicio)
        janela_b = comum.interpolar_na_grade(ensaio_b, grade + inicio)
        validos = np.isfinite(janela_a) & np.isfinite(janela_b)
        if not np.any(validos):
            continue

        normalizadas = comum.normalizar_linhas(
            np.vstack([janela_a[validos], janela_b[validos]])
        )
        n_amostras = int(normalizadas.shape[1])
        if n_amostras < 2:
            continue

        correlacao = comum.correlacao_pearson(
            normalizadas[0], normalizadas[1]
        )
        linhas.append(
            {
                "inicio_s": float(inicio),
                "fim_s": float(inicio + janela_s),
                "n_amostras": n_amostras,
                "correlacao": correlacao,
            }
        )

    return pd.DataFrame(linhas)


def resumir(tabela: pd.DataFrame, janela_s: float) -> dict:
    melhor = tabela.loc[tabela["correlacao"].idxmax()]
    pior = tabela.loc[tabela["correlacao"].idxmin()]
    return {
        "arquivo_a": ARQUIVO_A,
        "arquivo_b": ARQUIVO_B,
        "janela_s": janela_s,
        "passo_s": PASSO_S,
        "n_janelas": int(len(tabela)),
        "correlacao_media": float(tabela["correlacao"].mean()),
        "correlacao_mediana": float(tabela["correlacao"].median()),
        "correlacao_desvio": float(tabela["correlacao"].std(ddof=0)),
        "correlacao_min": float(pior["correlacao"]),
        "correlacao_min_inicio_s": float(pior["inicio_s"]),
        "correlacao_max": float(melhor["correlacao"]),
        "correlacao_max_inicio_s": float(melhor["inicio_s"]),
    }


def plotar_series(
    ensaio_a: comum.Ensaio,
    ensaio_b: comum.Ensaio,
    caminho: Path,
) -> None:
    duracao_comum = min(ensaio_a.duracao_s, ensaio_b.duracao_s)
    t_pico = comum.localizar_pico(ensaio_a)
    inicio_zoom = max(0.0, t_pico - 6.0)
    fim_zoom = min(duracao_comum, t_pico + 6.0)

    fig, (ax_topo, ax_zoom) = plt.subplots(
        2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [1.2, 1]}
    )

    ax_topo.plot(
        ensaio_a.tempo_s,
        ensaio_a.corrente,
        color=COR_A,
        linewidth=1.4,
        label=ARQUIVO_A,
    )
    ax_topo.plot(
        ensaio_b.tempo_s,
        ensaio_b.corrente,
        color=COR_B,
        linewidth=1.4,
        linestyle="--",
        label=ARQUIVO_B,
    )
    ax_topo.axvspan(0.0, duracao_comum, color="#0f4c5c", alpha=0.06)
    ax_topo.axvspan(inicio_zoom, fim_zoom, color="#f2b134", alpha=0.18)
    ax_topo.set_title("Series completas de corrente (area comum destacada)")
    ax_topo.set_xlabel("Tempo decorrido (s)")
    ax_topo.set_ylabel("Corrente (A)")
    ax_topo.grid(True, linestyle="--", alpha=0.35)
    ax_topo.legend(fontsize=9)

    mascara_a = (ensaio_a.tempo_s >= inicio_zoom) & (
        ensaio_a.tempo_s <= fim_zoom
    )
    mascara_b = (ensaio_b.tempo_s >= inicio_zoom) & (
        ensaio_b.tempo_s <= fim_zoom
    )
    ax_zoom.plot(
        ensaio_a.tempo_s[mascara_a],
        ensaio_a.corrente[mascara_a],
        color=COR_A,
        linewidth=2.0,
        label=ARQUIVO_A,
    )
    ax_zoom.plot(
        ensaio_b.tempo_s[mascara_b],
        ensaio_b.corrente[mascara_b],
        color=COR_B,
        linewidth=2.0,
        linestyle="--",
        label=ARQUIVO_B,
    )
    ax_zoom.set_title(f"Zoom em torno do pico ({t_pico:.1f} s)")
    ax_zoom.set_xlabel("Tempo decorrido (s)")
    ax_zoom.set_ylabel("Corrente (A)")
    ax_zoom.grid(True, linestyle="--", alpha=0.35)
    ax_zoom.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def plotar_timeline(
    detalhes: dict[float, pd.DataFrame],
    caminho: Path,
) -> None:
    tamanhos = sorted(detalhes)
    todas = np.concatenate(
        [detalhes[janela]["correlacao"].to_numpy() for janela in tamanhos]
    )
    limite_inferior, limite_superior = limites_correlacao(todas)

    fig, eixos = plt.subplots(
        len(tamanhos),
        1,
        figsize=(11, 2.4 * len(tamanhos)),
        sharex=True,
        sharey=True,
    )
    if len(tamanhos) == 1:
        eixos = [eixos]

    norm = Normalize(vmin=limite_inferior, vmax=limite_superior)
    cmap = plt.get_cmap(CMAP_CORR)

    for eixo, janela in zip(eixos, tamanhos):
        tabela = detalhes[janela]
        eixo.scatter(
            tabela["inicio_s"],
            tabela["correlacao"],
            c=tabela["correlacao"],
            cmap=cmap,
            norm=norm,
            s=14,
            zorder=3,
        )
        eixo.plot(
            tabela["inicio_s"],
            tabela["correlacao"],
            color="#555555",
            linewidth=0.7,
            alpha=0.5,
            zorder=2,
        )
        media = float(tabela["correlacao"].mean())
        eixo.axhline(
            media, color="#0f4c5c", linestyle="--", linewidth=1.4, zorder=4
        )
        eixo.text(
            tabela["inicio_s"].iloc[0],
            min(limite_superior - 0.02, media + 0.05),
            f"media = {media:.3f}",
            color="#0f4c5c",
            fontsize=8.5,
        )
        eixo.set_ylabel("Correlacao")
        eixo.set_ylim(limite_inferior, limite_superior)
        eixo.set_title(f"Janela de {janela:.0f} s", loc="left", fontsize=11)
        eixo.grid(True, linestyle="--", alpha=0.3)

    eixos[-1].set_xlabel("Inicio da janela (s)")
    fig.suptitle(
        "Correlacao de Pearson ao longo do tempo (mesmo instante, t vs t)",
        fontsize=13,
    )
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=eixos,
        orientation="vertical",
        fraction=0.025,
        pad=0.02,
        label="Correlacao de Pearson",
    )
    fig.savefig(caminho, dpi=comum.DPI, bbox_inches="tight")
    plt.close(fig)


def plotar_resumo(resumo: pd.DataFrame, caminho: Path) -> None:
    janelas = resumo["janela_s"].to_numpy()
    posicoes = np.arange(len(janelas))
    largura = 0.38

    valores = np.concatenate(
        [
            resumo["correlacao_min"].to_numpy(),
            resumo["correlacao_max"].to_numpy(),
            resumo["correlacao_media"].to_numpy(),
            resumo["correlacao_mediana"].to_numpy(),
        ]
    )
    limite_inferior, limite_superior = limites_correlacao(valores)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(
        posicoes - largura / 2,
        resumo["correlacao_media"] - limite_inferior,
        largura,
        bottom=limite_inferior,
        yerr=resumo["correlacao_desvio"],
        capsize=4,
        color="#4C72B0",
        edgecolor="black",
        alpha=0.9,
        label="Media (barra de erro = desvio)",
    )
    ax.bar(
        posicoes + largura / 2,
        resumo["correlacao_mediana"] - limite_inferior,
        largura,
        bottom=limite_inferior,
        color="#DD8452",
        edgecolor="black",
        alpha=0.9,
        label="Mediana",
    )
    ax.scatter(
        posicoes - largura / 2,
        resumo["correlacao_min"],
        color="#b23a48",
        marker="v",
        s=45,
        zorder=4,
        label="Minimo",
    )
    ax.scatter(
        posicoes - largura / 2,
        resumo["correlacao_max"],
        color="#2a9d3a",
        marker="^",
        s=45,
        zorder=4,
        label="Maximo",
    )

    for posicao, media in zip(
        posicoes - largura / 2, resumo["correlacao_media"]
    ):
        ax.text(
            posicao,
            min(limite_superior, media + 0.03),
            f"{media:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(posicoes)
    ax.set_xticklabels([f"{janela:.0f} s" for janela in janelas])
    ax.set_ylim(limite_inferior, limite_superior)
    ax.set_xlabel("Tamanho da janela")
    ax.set_ylabel("Correlacao de Pearson")
    ax.set_title("Resumo da correlacao por tamanho de janela")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def plotar_mapa(
    detalhes: dict[float, pd.DataFrame],
    duracao_comum: float,
    caminho: Path,
) -> None:
    tamanhos = sorted(detalhes)
    grade_tempo = np.arange(0.0, duracao_comum + 0.001, 0.25)
    matriz = np.full((len(tamanhos), grade_tempo.size), np.nan)

    for i, janela in enumerate(tamanhos):
        tabela = detalhes[janela]
        matriz[i] = np.interp(
            grade_tempo,
            tabela["inicio_s"].to_numpy(),
            tabela["correlacao"].to_numpy(),
            left=np.nan,
            right=np.nan,
        )

    limite_inferior, limite_superior = limites_correlacao(matriz)

    fig, ax = plt.subplots(figsize=(12, 4.6))
    imagem = ax.imshow(
        matriz,
        aspect="auto",
        origin="lower",
        cmap=CMAP_CORR,
        vmin=limite_inferior,
        vmax=limite_superior,
        extent=[grade_tempo[0], grade_tempo[-1], 0.5, len(tamanhos) + 0.5],
    )
    ax.set_yticks(np.arange(1, len(tamanhos) + 1))
    ax.set_yticklabels([f"{janela:.0f} s" for janela in tamanhos])
    ax.set_xlabel("Tempo decorrido (s)")
    ax.set_ylabel("Tamanho da janela")
    ax.set_title("Mapa de correlacao de Pearson: tempo x tamanho de janela")
    fig.colorbar(imagem, ax=ax, label="Correlacao de Pearson")
    fig.tight_layout()
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def _janela_normalizada(
    ensaio: comum.Ensaio,
    inicio_s: float,
    janela_s: float,
) -> np.ndarray:
    grade = comum.criar_grade(0.0, janela_s)
    janela = comum.interpolar_na_grade(ensaio, grade + inicio_s)
    return comum.normalizar_linhas(janela[None, :])[0]


def plotar_exemplo_correlacao(
    ensaio_a: comum.Ensaio,
    ensaio_b: comum.Ensaio,
    tabela_5s: pd.DataFrame,
    caminho: Path,
) -> None:
    melhor = tabela_5s.loc[tabela_5s["correlacao"].idxmax()]
    pior = tabela_5s.loc[tabela_5s["correlacao"].idxmin()]
    casos = [
        ("Momento MAIS parecido", melhor, "#2a9d3a"),
        ("Momento MENOS parecido", pior, "#b23a48"),
    ]

    fig, eixos = plt.subplots(2, 2, figsize=(12, 8))
    for linha, (titulo, caso, cor) in enumerate(casos):
        inicio = float(caso["inicio_s"])
        serie_a = _janela_normalizada(ensaio_a, inicio, 5.0)
        serie_b = _janela_normalizada(ensaio_b, inicio, 5.0)
        tempo = comum.criar_grade(0.0, 5.0)

        ax_curvas = eixos[linha, 0]
        ax_curvas.plot(
            tempo,
            serie_a,
            color=COR_A,
            linewidth=1.8,
            label=ARQUIVO_A,
        )
        ax_curvas.plot(
            tempo,
            serie_b,
            color=COR_B,
            linewidth=1.8,
            linestyle="--",
            label=ARQUIVO_B,
        )
        ax_curvas.set_title(
            f"{titulo} (t = {inicio:.2f} s, r = "
            f"{caso['correlacao']:.3f})",
            fontsize=10,
            color=cor,
        )
        ax_curvas.set_xlabel("Tempo dentro da janela (s)")
        ax_curvas.set_ylabel("Corrente normalizada")
        ax_curvas.grid(True, linestyle="--", alpha=0.35)
        ax_curvas.legend(fontsize=8)

        ax_dispersao = eixos[linha, 1]
        ax_dispersao.scatter(
            serie_a,
            serie_b,
            s=18,
            color=cor,
            alpha=0.75,
            edgecolor="white",
            linewidth=0.3,
        )
        coeficientes = np.polyfit(serie_a, serie_b, 1)
        eixo_x = np.array([serie_a.min(), serie_a.max()])
        ax_dispersao.plot(
            eixo_x,
            np.polyval(coeficientes, eixo_x),
            color="#333333",
            linewidth=1.5,
            label="Reta ajustada",
        )
        ax_dispersao.set_title(
            f"Dispersao A x B (r = {caso['correlacao']:.3f})", fontsize=10
        )
        ax_dispersao.set_xlabel("Janela A (normalizada)")
        ax_dispersao.set_ylabel("Janela B (normalizada)")
        ax_dispersao.grid(True, linestyle="--", alpha=0.35)
        ax_dispersao.legend(fontsize=8)

    fig.suptitle(
        "Como a correlacao de Pearson compara as janelas de 5 s "
        "(exemplos extremos)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def main() -> None:
    caminho_a = PASTA / ARQUIVO_A
    caminho_b = PASTA / ARQUIVO_B
    if not caminho_a.exists() or not caminho_b.exists():
        raise SystemExit(
            f"Arquivos nao encontrados:\n  {caminho_a}\n  {caminho_b}"
        )

    ensaio_a = comum.carregar_ensaio(caminho_a)
    ensaio_b = comum.carregar_ensaio(caminho_b)
    duracao_comum = min(ensaio_a.duracao_s, ensaio_b.duracao_s)

    PASTA_DETALHE.mkdir(exist_ok=True)

    print("=" * 74)
    print("Janela deslizante com correlacao de Pearson - Pedra Molhada")
    print("=" * 74)
    print(f"Par A : {ARQUIVO_A} ({ensaio_a.duracao_s:.2f} s)")
    print(f"Par B : {ARQUIVO_B} ({ensaio_b.duracao_s:.2f} s)")
    print(f"Duracao comum : {duracao_comum:.2f} s")
    print(f"Janelas       : {', '.join(f'{j:.0f}' for j in JANELAS_S)} s")
    print(f"Passo         : {PASSO_S:.2f} s")
    print("=" * 74)

    detalhes: dict[float, pd.DataFrame] = {}
    resumos: list[dict] = []

    for janela in JANELAS_S:
        tabela = comparar_mesmo_instante(ensaio_a, ensaio_b, janela)
        detalhes[janela] = tabela
        resumos.append(resumir(tabela, janela))

        caminho_detalhe = PASTA_DETALHE / f"detalhe-{janela:.0f}s.csv"
        tabela.to_csv(caminho_detalhe, index=False, float_format="%.6f")

    resumo = pd.DataFrame(resumos)
    resumo.to_csv(ARQ_RESUMO_CSV, index=False, float_format="%.6f")

    print("\nResumo por janela")
    print("-" * 74)
    print(
        f"{'janela':>7} | {'n':>4} | {'media':>7} | {'mediana':>7} | "
        f"{'min':>7} | {'max':>7} | {'desvio':>7}"
    )
    for linha in resumo.itertuples():
        print(
            f"{linha.janela_s:>6.0f}s | {linha.n_janelas:>4d} | "
            f"{linha.correlacao_media:>7.3f} | "
            f"{linha.correlacao_mediana:>7.3f} | "
            f"{linha.correlacao_min:>7.3f} | "
            f"{linha.correlacao_max:>7.3f} | "
            f"{linha.correlacao_desvio:>7.3f}"
        )

    print("\nGerando graficos...")
    arq_series = (
        PASTA_ANALISE / f"janela-deslizante-pearson-series-{SUFIXO}.png"
    )
    arq_timeline = (
        PASTA_ANALISE / f"janela-deslizante-pearson-timeline-{SUFIXO}.png"
    )
    arq_resumo_png = (
        PASTA_ANALISE / f"janela-deslizante-pearson-resumo-{SUFIXO}.png"
    )
    arq_mapa = (
        PASTA_ANALISE / f"janela-deslizante-pearson-mapa-{SUFIXO}.png"
    )
    arq_exemplo = (
        PASTA_ANALISE
        / f"janela-deslizante-pearson-exemplo-correlacao-{SUFIXO}.png"
    )

    plotar_series(ensaio_a, ensaio_b, arq_series)
    plotar_timeline(detalhes, arq_timeline)
    plotar_resumo(resumo, arq_resumo_png)
    plotar_mapa(detalhes, duracao_comum, arq_mapa)
    plotar_exemplo_correlacao(ensaio_a, ensaio_b, detalhes[5.0], arq_exemplo)

    print("\nArquivos gerados")
    print("-" * 74)
    print(f"CSV resumo     : {ARQ_RESUMO_CSV}")
    print(f"CSV detalhes   : {PASTA_DETALHE}")
    print(f"PNG series     : {arq_series}")
    print(f"PNG timeline   : {arq_timeline}")
    print(f"PNG resumo     : {arq_resumo_png}")
    print(f"PNG mapa       : {arq_mapa}")
    print(f"PNG exemplo    : {arq_exemplo}")
    print("\nConcluido.")


if __name__ == "__main__":
    main()
