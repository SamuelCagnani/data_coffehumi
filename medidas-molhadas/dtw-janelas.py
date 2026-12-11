#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dtw-janelas.py
==============

Similaridade por DTW em janelas deslizantes para UM par de ensaios.

Par analisado
-------------
    360kgPedraMolhada.csv  x  360kgPedraMolhada(2).csv

Metodo
------
Para cada tamanho de janela W (3, 5, 7 e 10 s):

  1. Desliza uma janela de W segundos ao longo do tempo, com passo fixo.
  2. Em cada instante t compara a janela de A com a janela de B no MESMO
     instante (t vs t).
  3. Cada janela e normalizada (z-score), para comparar a FORMA da curva e
     nao o nivel absoluto de corrente.
  4. Calcula a distancia DTW entre as duas janelas.
  5. Converte a distancia em similaridade de 0 a 1:

         similaridade = clip(1 - DTW / (2 * sqrt(n)), 0, 1)

     onde n e o numero de amostras da janela. Curvas identicas -> 1;
     curvas muito diferentes -> tende a 0.

Saidas
------
    dtw-janelas-resumo-molhada.csv
    dtw-janelas/detalhe-3s.csv ... detalhe-10s.csv
    dtw-janelas-series-molhada.png
    dtw-janelas-timeline-molhada.png
    dtw-janelas-resumo-molhada.png
    dtw-janelas-mapa-molhada.png
    dtw-janelas-exemplo-alinhamento-molhada.png
    relatorio-dtw-janelas-molhada.html

Como executar
-------------
    .venv/bin/python medidas-molhadas/dtw-janelas.py
"""

from __future__ import annotations

import html
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from tslearn.metrics import dtw, dtw_path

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
PASTA_DETALHE = PASTA / "dtw-janelas"
ARQ_RESUMO_CSV = PASTA / f"dtw-janelas-resumo-{SUFIXO}.csv"
ARQ_RELATORIO = PASTA / f"relatorio-dtw-janelas-{SUFIXO}.html"

COR_A = "#0f4c5c"
COR_B = "#c8553d"
CMAP_SIM = "RdYlGn"


def distancia_para_similaridade(distancia: float, n_amostras: int) -> float:
    """Converte uma distancia DTW em similaridade normalizada de 0 a 1."""
    if n_amostras <= 0:
        return 0.0
    limite = 2.0 * np.sqrt(n_amostras)
    similaridade = 1.0 - distancia / limite
    return float(np.clip(similaridade, 0.0, 1.0))


def comparar_mesmo_instante(
    ensaio_a: comum.Ensaio,
    ensaio_b: comum.Ensaio,
    janela_s: float,
    passo_s: float = PASSO_S,
) -> pd.DataFrame:
    """Compara janelas de A e B que comecam no mesmo instante t."""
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
        distancia = float(dtw(normalizadas[0], normalizadas[1]))
        similaridade = distancia_para_similaridade(distancia, n_amostras)

        linhas.append(
            {
                "inicio_s": float(inicio),
                "fim_s": float(inicio + janela_s),
                "n_amostras": n_amostras,
                "distancia_dtw": distancia,
                "similaridade": similaridade,
            }
        )

    return pd.DataFrame(linhas)


def resumir(tabela: pd.DataFrame, janela_s: float) -> dict:
    melhor = tabela.loc[tabela["similaridade"].idxmax()]
    pior = tabela.loc[tabela["similaridade"].idxmin()]
    return {
        "arquivo_a": ARQUIVO_A,
        "arquivo_b": ARQUIVO_B,
        "janela_s": janela_s,
        "passo_s": PASSO_S,
        "n_janelas": int(len(tabela)),
        "sim_media": float(tabela["similaridade"].mean()),
        "sim_mediana": float(tabela["similaridade"].median()),
        "sim_desvio": float(tabela["similaridade"].std(ddof=0)),
        "sim_min": float(pior["similaridade"]),
        "sim_min_inicio_s": float(pior["inicio_s"]),
        "sim_max": float(melhor["similaridade"]),
        "sim_max_inicio_s": float(melhor["inicio_s"]),
        "dtw_media": float(tabela["distancia_dtw"].mean()),
        "dtw_mediana": float(tabela["distancia_dtw"].median()),
    }


def plotar_series(ensaio_a: comum.Ensaio, ensaio_b: comum.Ensaio, caminho: Path) -> None:
    """Visao geral das duas series e zoom na regiao do pico."""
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
        label=f"{ARQUIVO_A}",
    )
    ax_topo.plot(
        ensaio_b.tempo_s,
        ensaio_b.corrente,
        color=COR_B,
        linewidth=1.4,
        linestyle="--",
        label=f"{ARQUIVO_B}",
    )
    ax_topo.axvspan(0.0, duracao_comum, color="#0f4c5c", alpha=0.06)
    ax_topo.axvspan(inicio_zoom, fim_zoom, color="#f2b134", alpha=0.18)
    ax_topo.set_title("Series completas de corrente (area comum destacada)")
    ax_topo.set_xlabel("Tempo decorrido (s)")
    ax_topo.set_ylabel("Corrente (A)")
    ax_topo.grid(True, linestyle="--", alpha=0.35)
    ax_topo.legend(fontsize=9)

    mascara_a = (ensaio_a.tempo_s >= inicio_zoom) & (ensaio_a.tempo_s <= fim_zoom)
    mascara_b = (ensaio_b.tempo_s >= inicio_zoom) & (ensaio_b.tempo_s <= fim_zoom)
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
    ax_zoom.set_title(
        f"Zoom em torno do pico ({t_pico:.1f} s) - regiao usada na comparacao"
    )
    ax_zoom.set_xlabel("Tempo decorrido (s)")
    ax_zoom.set_ylabel("Corrente (A)")
    ax_zoom.grid(True, linestyle="--", alpha=0.35)
    ax_zoom.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def plotar_timeline(detalhes: dict[float, pd.DataFrame], caminho: Path) -> None:
    """Similaridade ao longo do tempo para cada tamanho de janela."""
    tamanhos = sorted(detalhes)
    fig, eixos = plt.subplots(
        len(tamanhos), 1, figsize=(11, 2.4 * len(tamanhos)), sharex=True, sharey=True
    )
    if len(tamanhos) == 1:
        eixos = [eixos]

    norm = Normalize(vmin=0.0, vmax=1.0)
    cmap = plt.get_cmap(CMAP_SIM)

    for eixo, janela in zip(eixos, tamanhos):
        tabela = detalhes[janela]
        eixo.scatter(
            tabela["inicio_s"],
            tabela["similaridade"],
            c=tabela["similaridade"],
            cmap=cmap,
            norm=norm,
            s=14,
            zorder=3,
        )
        eixo.plot(
            tabela["inicio_s"],
            tabela["similaridade"],
            color="#555555",
            linewidth=0.7,
            alpha=0.5,
            zorder=2,
        )
        media = float(tabela["similaridade"].mean())
        eixo.axhline(
            media, color="#0f4c5c", linestyle="--", linewidth=1.4, zorder=4
        )
        eixo.text(
            tabela["inicio_s"].iloc[0],
            min(0.98, media + 0.06),
            f"media = {media:.3f}",
            color="#0f4c5c",
            fontsize=8.5,
        )
        eixo.set_ylabel("Similaridade")
        eixo.set_ylim(0.0, 1.02)
        eixo.set_title(f"Janela de {janela:.0f} s", loc="left", fontsize=11)
        eixo.grid(True, linestyle="--", alpha=0.3)

    eixos[-1].set_xlabel("Inicio da janela (s)")
    fig.suptitle(
        "Similaridade DTW ao longo do tempo (mesmo instante, t vs t)",
        fontsize=13,
    )
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=eixos,
        orientation="vertical",
        fraction=0.025,
        pad=0.02,
        label="Similaridade (0 = diferente, 1 = identico)",
    )
    fig.savefig(caminho, dpi=comum.DPI, bbox_inches="tight")
    plt.close(fig)


def plotar_resumo(resumo: pd.DataFrame, caminho: Path) -> None:
    """Barras com media/mediana e dispersao da similaridade por janela."""
    janelas = resumo["janela_s"].to_numpy()
    posicoes = np.arange(len(janelas))
    largura = 0.38

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(
        posicoes - largura / 2,
        resumo["sim_media"],
        largura,
        yerr=resumo["sim_desvio"],
        capsize=4,
        color="#4C72B0",
        edgecolor="black",
        alpha=0.9,
        label="Media (barra de erro = desvio)",
    )
    ax.bar(
        posicoes + largura / 2,
        resumo["sim_mediana"],
        largura,
        color="#DD8452",
        edgecolor="black",
        alpha=0.9,
        label="Mediana",
    )
    ax.scatter(
        posicoes - largura / 2,
        resumo["sim_min"],
        color="#b23a48",
        marker="v",
        s=45,
        zorder=4,
        label="Minimo",
    )
    ax.scatter(
        posicoes - largura / 2,
        resumo["sim_max"],
        color="#2a9d3a",
        marker="^",
        s=45,
        zorder=4,
        label="Maximo",
    )

    for posicao, media in zip(posicoes - largura / 2, resumo["sim_media"]):
        ax.text(
            posicao,
            min(0.98, media + 0.03),
            f"{media:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(posicoes)
    ax.set_xticklabels([f"{j:.0f} s" for j in janelas])
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Tamanho da janela")
    ax.set_ylabel("Similaridade DTW")
    ax.set_title("Resumo da similaridade por tamanho de janela")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def plotar_mapa(
    detalhes: dict[float, pd.DataFrame], duracao_comum: float, caminho: Path
) -> None:
    """Heatmap tempo x tamanho de janela."""
    tamanhos = sorted(detalhes)
    grade_tempo = np.arange(0.0, duracao_comum + 0.001, 0.25)
    matriz = np.full((len(tamanhos), grade_tempo.size), np.nan)

    for i, janela in enumerate(tamanhos):
        tabela = detalhes[janela]
        matriz[i] = np.interp(
            grade_tempo,
            tabela["inicio_s"].to_numpy(),
            tabela["similaridade"].to_numpy(),
            left=np.nan,
            right=np.nan,
        )

    fig, ax = plt.subplots(figsize=(12, 4.6))
    imagem = ax.imshow(
        matriz,
        aspect="auto",
        origin="lower",
        cmap=CMAP_SIM,
        vmin=0.0,
        vmax=1.0,
        extent=[grade_tempo[0], grade_tempo[-1], 0.5, len(tamanhos) + 0.5],
    )
    ax.set_yticks(np.arange(1, len(tamanhos) + 1))
    ax.set_yticklabels([f"{j:.0f} s" for j in tamanhos])
    ax.set_xlabel("Tempo decorrido (s)")
    ax.set_ylabel("Tamanho da janela")
    ax.set_title("Mapa de similaridade DTW: tempo x tamanho de janela")
    fig.colorbar(imagem, ax=ax, label="Similaridade DTW")
    fig.tight_layout()
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def _janela_normalizada(
    ensaio: comum.Ensaio, inicio_s: float, janela_s: float
) -> np.ndarray:
    grade = comum.criar_grade(0.0, janela_s)
    janela = comum.interpolar_na_grade(ensaio, grade + inicio_s)
    return comum.normalizar_linhas(janela[None, :])[0]


def plotar_exemplo_alinhamento(
    ensaio_a: comum.Ensaio,
    ensaio_b: comum.Ensaio,
    tabela_5s: pd.DataFrame,
    caminho: Path,
) -> None:
    """Exemplos didaticos de alinhamento DTW: momento mais e menos parecido."""
    melhor = tabela_5s.loc[tabela_5s["similaridade"].idxmax()]
    pior = tabela_5s.loc[tabela_5s["similaridade"].idxmin()]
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
        caminho_dtw, _ = dtw_path(serie_a, serie_b)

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
            f"{titulo} (t = {inicio:.2f} s, similaridade = "
            f"{caso['similaridade']:.3f})",
            fontsize=10,
            color=cor,
        )
        ax_curvas.set_xlabel("Tempo dentro da janela (s)")
        ax_curvas.set_ylabel("Corrente normalizada")
        ax_curvas.grid(True, linestyle="--", alpha=0.35)
        ax_curvas.legend(fontsize=8)

        ax_custo = eixos[linha, 1]
        custo = (serie_a[:, None] - serie_b[None, :]) ** 2
        ax_custo.imshow(
            custo.T, origin="lower", aspect="auto", cmap="magma"
        )
        ax_custo.plot(
            [i for i, _ in caminho_dtw],
            [j for _, j in caminho_dtw],
            color="cyan",
            linewidth=1.5,
            label="Caminho otimo do DTW",
        )
        ax_custo.set_title(
            "Matriz de custo e caminho de alinhamento", fontsize=10
        )
        ax_custo.set_xlabel("Amostras de A")
        ax_custo.set_ylabel("Amostras de B")
        ax_custo.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "Como o DTW alinha as janelas de 5 s (exemplos extremos)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(caminho, dpi=comum.DPI)
    plt.close(fig)


def gerar_relatorio(
    resumo: pd.DataFrame,
    detalhes: dict[float, pd.DataFrame],
    ensaio_a: comum.Ensaio,
    ensaio_b: comum.Ensaio,
    caminho: Path,
) -> None:
    """Gera um relatorio HTML didatico com tabelas e figuras."""
    melhor_media = resumo.loc[resumo["sim_media"].idxmax()]
    pior_media = resumo.loc[resumo["sim_media"].idxmin()]
    tabela_5s = detalhes[5.0]
    momento_pior = tabela_5s.loc[tabela_5s["similaridade"].idxmin()]
    momento_melhor = tabela_5s.loc[tabela_5s["similaridade"].idxmax()]

    linhas_tabela = []
    for linha in resumo.itertuples():
        linhas_tabela.append(
            "<tr>"
            f"<td>{linha.janela_s:.0f} s</td>"
            f"<td>{linha.n_janelas}</td>"
            f"<td>{linha.sim_media:.3f}</td>"
            f"<td>{linha.sim_mediana:.3f}</td>"
            f"<td>{linha.sim_min:.3f}</td>"
            f"<td>{linha.sim_max:.3f}</td>"
            f"<td>{linha.dtw_media:.3f}</td>"
            "</tr>"
        )
    corpo_tabela = "\n".join(linhas_tabela)

    data = datetime.now().strftime("%d/%m/%Y %H:%M")
    duracao_comum = min(ensaio_a.duracao_s, ensaio_b.duracao_s)

    html_texto = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>Relatorio DTW em janelas - Pedra Molhada 360 kg</title>
<style>
  @page {{ size: A4; margin: 18mm; }}
  * {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  body {{
    font-family: "Liberation Sans", Arial, sans-serif;
    font-size: 10.5pt; line-height: 1.55; color: #222; margin: 0;
  }}
  .cabecalho {{ border-bottom: 3px solid #0f4c5c; padding-bottom: 14px; margin-bottom: 22px; }}
  .cabecalho .tipo {{ font-size: 8.5pt; letter-spacing: 1.4px; text-transform: uppercase; color: #5f6b70; margin-bottom: 6px; }}
  h1 {{ font-size: 20pt; line-height: 1.2; color: #0f4c5c; margin: 0 0 8px 0; }}
  .subtitulo {{ font-size: 11pt; color: #4a555a; margin: 0 0 10px 0; }}
  .meta {{ font-size: 9pt; color: #6a7478; margin: 0; }}
  h2 {{ font-size: 14pt; color: #0f4c5c; margin: 26px 0 8px 0; border-left: 4px solid #0f4c5c; padding-left: 8px; }}
  h3 {{ font-size: 11.5pt; color: #0f4c5c; margin: 18px 0 6px 0; }}
  p {{ margin: 6px 0; text-align: justify; }}
  .caixa {{ background: #f2f6f7; border-left: 4px solid #0f4c5c; padding: 10px 14px; margin: 12px 0; border-radius: 3px; }}
  .formula {{ background: #f8f8f8; border: 1px solid #dcdcdc; padding: 10px 14px; font-family: monospace; font-size: 10pt; margin: 10px 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 9.5pt; }}
  th, td {{ border: 1px solid #cfd8dc; padding: 6px 8px; text-align: center; }}
  th {{ background: #0f4c5c; color: white; }}
  tr:nth-child(even) td {{ background: #f7f9fa; }}
  .figura {{ margin: 18px 0; text-align: center; page-break-inside: avoid; }}
  .figura img {{ max-width: 100%; border: 1px solid #e0e0e0; }}
  .legenda {{ font-size: 9pt; color: #555; margin-top: 5px; text-align: justify; }}
  ul {{ margin: 6px 0 6px 20px; }}
  li {{ margin: 4px 0; text-align: justify; }}
  .rodape {{ margin-top: 30px; padding-top: 10px; border-top: 1px solid #dcdcdc; font-size: 8.5pt; color: #777; }}
</style>
</head>
<body>
<div class="cabecalho">
  <div class="tipo">Relatorio de analise de dados</div>
  <h1>Similaridade por DTW em janelas deslizantes</h1>
  <div class="subtitulo">Pedra Molhada 360 kg - comparacao entre duas repeticoes do ensaio</div>
  <p class="meta">Par: {html.escape(ARQUIVO_A)} x {html.escape(ARQUIVO_B)} &nbsp;|&nbsp; Gerado em {data}</p>
</div>

<h2>1. Objetivo</h2>
<p>
Este relatorio mede o quanto duas repeticoes do mesmo ensaio de Pedra Molhada a 360 kg
se parecem ao longo do tempo. Em vez da correlacao de Pearson ponto a ponto, usamos
o <strong>DTW (Dynamic Time Warping)</strong>, que compara a <em>forma</em> das curvas
mesmo quando uma delas esta levemente adiantada ou atrasada. A comparacao e feita em
janelas deslizantes de <strong>3, 5, 7 e 10 segundos</strong>.
</p>

<h2>2. O que e o DTW?</h2>
<p>
Duas curvas podem representar o mesmo fenomeno fisico, mas com pequenos deslocamentos
no tempo. A distancia euclidiana compara sempre o instante <em>t</em> da curva A com o
mesmo instante <em>t</em> da curva B; se um evento ocorre 0,2 s antes em uma delas, a
euclidiana "ve" uma grande diferenca, mesmo que as formas sejam iguais.
</p>
<p>
O DTW resolve isso procurando o <strong>melhor alinhamento possivel</strong> entre as
duas curvas, podendo esticar ou encolher o eixo do tempo. A distancia final e a raiz
da soma das diferencas ao quadrado ao longo do caminho otimo:
</p>
<div class="formula">DTW(A, B) = sqrt( soma de (A[i] - B[j])^2 para cada par (i, j) do caminho otimo )</div>
<p>
Quanto <strong>menor</strong> a distancia, mais parecidas sao as curvas. Neste relatorio,
para facilitar a leitura, convertemos a distancia em uma <strong>similaridade de 0 a 1</strong>,
em que 1 significa curvas identicas e 0 significa curvas muito diferentes.
</p>
<div class="caixa">
<strong>Em uma frase:</strong> o DTW compara o "desenho" das curvas, permitindo pequenos
deslocamentos no tempo, enquanto a comparacao ponto a ponto e rigida.
</div>

<h2>3. Metodologia</h2>
<ul>
  <li><strong>Par analisado:</strong> {html.escape(ARQUIVO_A)} x {html.escape(ARQUIVO_B)}.</li>
  <li><strong>Janelas:</strong> 3, 5, 7 e 10 s, deslizando com passo de {PASSO_S:.2f} s.</li>
  <li><strong>Pareamento:</strong> a janela de A que comeca em <em>t</em> e comparada com a
      janela de B que tambem comeca em <em>t</em> (mesmo instante).</li>
  <li><strong>Normalizacao:</strong> cada janela e padronizada (z-score), para comparar a
      forma e nao o nivel absoluto de corrente.</li>
  <li><strong>Duracao comum:</strong> 0 a {duracao_comum:.2f} s (menor duracao entre os dois ensaios).</li>
  <li><strong>Similaridade:</strong> <span class="formula" style="display:inline;padding:2px 6px;">sim = clip(1 - DTW / (2 * sqrt(n)), 0, 1)</span>,
      em que <em>n</em> e o numero de amostras da janela.</li>
</ul>

<h2>4. Resultados</h2>
<h3>4.1 Tabela resumo</h3>
<table>
  <thead>
    <tr>
      <th>Janela</th><th>N de janelas</th><th>Similaridade media</th>
      <th>Mediana</th><th>Minimo</th><th>Maximo</th><th>DTW medio</th>
    </tr>
  </thead>
  <tbody>
    {corpo_tabela}
  </tbody>
</table>

<div class="figura">
  <img src="dtw-janelas-series-molhada.png" alt="Series completas e zoom no pico">
  <div class="legenda">
    <strong>Figura 1.</strong> Series completas de corrente dos dois ensaios e zoom na
    regiao do pico. A faixa clara indica o trecho comum usado nas comparacoes.
  </div>
</div>

<div class="figura">
  <img src="dtw-janelas-timeline-molhada.png" alt="Similaridade ao longo do tempo por janela">
  <div class="legenda">
    <strong>Figura 2.</strong> Similaridade DTW ao longo do tempo para cada tamanho de
    janela. Pontos verdes indicam trechos mais parecidos; pontos vermelhos, trechos mais
    diferentes. A linha tracejada e a media do tamanho de janela correspondente.
  </div>
</div>

<div class="figura">
  <img src="dtw-janelas-resumo-molhada.png" alt="Resumo por tamanho de janela">
  <div class="legenda">
    <strong>Figura 3.</strong> Comparacao entre os tamanhos de janela. As barras mostram
    a media e a mediana; os marcadores indicam os valores minimo e maximo observados.
  </div>
</div>

<div class="figura">
  <img src="dtw-janelas-mapa-molhada.png" alt="Mapa tempo x janela">
  <div class="legenda">
    <strong>Figura 4.</strong> Mapa de calor da similaridade em funcao do tempo (eixo x)
    e do tamanho da janela (eixo y). Regioes verdes concentram os trechos em que as duas
    repeticoes mais concordam.
  </div>
</div>

<div class="figura">
  <img src="dtw-janelas-exemplo-alinhamento-molhada.png" alt="Exemplos de alinhamento DTW">
  <div class="legenda">
    <strong>Figura 5.</strong> Exemplos didaticos com janelas de 5 s. A coluna da esquerda
    mostra as curvas normalizadas antes do alinhamento; a da direita mostra a matriz de
    custo e o caminho otimo escolhido pelo DTW. Em cima, o momento mais parecido; embaixo,
    o mais diferente.
  </div>
</div>

<h2>5. Leitura dos resultados</h2>
<ul>
  <li>A maior similaridade media ocorreu com a janela de
      <strong>{melhor_media['janela_s']:.0f} s</strong>
      (media = {melhor_media['sim_media']:.3f}).</li>
  <li>A menor similaridade media ocorreu com a janela de
      <strong>{pior_media['janela_s']:.0f} s</strong>
      (media = {pior_media['sim_media']:.3f}).</li>
  <li>Com janelas de 5 s, o trecho <strong>mais parecido</strong> comecou em
      {momento_melhor['inicio_s']:.2f} s (similaridade {momento_melhor['similaridade']:.3f});
      o <strong>menos parecido</strong>, em {momento_pior['inicio_s']:.2f} s
      (similaridade {momento_pior['similaridade']:.3f}).</li>
</ul>
<p>
De modo geral, janelas maiores tendem a suavizar diferencas pontuais, enquanto janelas
menores destacam variacoes locais. A comparacao permite identificar em quais trechos do
ensaio as duas repeticoes concordam mais e em quais ha maior divergencia.
</p>

<h2>6. Conclusao</h2>
<p>
A analise por DTW mostrou que as duas repeticoes de Pedra Molhada a 360 kg apresentam
similaridade <strong>{resumo['sim_media'].min():.3f} a {resumo['sim_media'].max():.3f}</strong>
(valores medios entre as janelas avaliadas). O uso de janelas deslizantes permite
localizar no tempo os trechos de maior e menor concordancia, o que nao seria possivel
com um unico coeficiente global. Os arquivos CSV gerados permitem reproduzir e auditar
todos os calculos.
</p>

<div class="rodape">
  Analise gerada automaticamente por <code>dtw-janelas.py</code>. Metodo: DTW sobre
  janelas normalizadas, comparadas no mesmo instante. Similaridade = 1 - DTW/(2*sqrt(n)),
  limitada ao intervalo [0, 1].
</div>
</body>
</html>
"""

    caminho.write_text(html_texto, encoding="utf-8")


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
    print("Similaridade DTW em janelas deslizantes - Pedra Molhada")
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
        f"{'janela':>7} | {'n':>4} | {'sim_media':>9} | {'mediana':>7} | "
        f"{'min':>6} | {'max':>6} | {'dtw_medio':>9}"
    )
    for linha in resumo.itertuples():
        print(
            f"{linha.janela_s:>6.0f}s | {linha.n_janelas:>4d} | "
            f"{linha.sim_media:>9.3f} | {linha.sim_mediana:>7.3f} | "
            f"{linha.sim_min:>6.3f} | {linha.sim_max:>6.3f} | "
            f"{linha.dtw_media:>9.3f}"
        )

    print("\nGerando graficos...")
    arq_series = PASTA / f"dtw-janelas-series-{SUFIXO}.png"
    arq_timeline = PASTA / f"dtw-janelas-timeline-{SUFIXO}.png"
    arq_resumo_png = PASTA / f"dtw-janelas-resumo-{SUFIXO}.png"
    arq_mapa = PASTA / f"dtw-janelas-mapa-{SUFIXO}.png"
    arq_exemplo = PASTA / f"dtw-janelas-exemplo-alinhamento-{SUFIXO}.png"

    plotar_series(ensaio_a, ensaio_b, arq_series)
    plotar_timeline(detalhes, arq_timeline)
    plotar_resumo(resumo, arq_resumo_png)
    plotar_mapa(detalhes, duracao_comum, arq_mapa)
    plotar_exemplo_alinhamento(ensaio_a, ensaio_b, detalhes[5.0], arq_exemplo)

    gerar_relatorio(resumo, detalhes, ensaio_a, ensaio_b, ARQ_RELATORIO)

    print("\nArquivos gerados")
    print("-" * 74)
    print(f"CSV resumo     : {ARQ_RESUMO_CSV}")
    print(f"CSV detalhes   : {PASTA_DETALHE}")
    print(f"PNG series     : {arq_series}")
    print(f"PNG timeline   : {arq_timeline}")
    print(f"PNG resumo     : {arq_resumo_png}")
    print(f"PNG mapa       : {arq_mapa}")
    print(f"PNG alinhamento: {arq_exemplo}")
    print(f"Relatorio HTML : {ARQ_RELATORIO}")
    print("\nConcluido.")


if __name__ == "__main__":
    main()
