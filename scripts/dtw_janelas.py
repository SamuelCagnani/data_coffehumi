from __future__ import annotations

import html
import sys
from datetime import datetime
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

from coffehumi.analises.dtw_janelas import (
    JANELAS_S,
    analisar_janelas,
)
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.dados import carregar_ensaios, selecionar_par
from coffehumi.dtw import caminho_dtw
from coffehumi.graficos import salvar_csv, salvar_figura
from coffehumi.series import (
    PASSO_DESLIZAMENTO_S,
    criar_grade,
    interpolar_na_grade,
    localizar_pico,
    normalizar_linhas,
)

COR_A = "#0f4c5c"
COR_B = "#c8553d"
CMAP_SIM = "RdYlGn"


def plotar_series(
    ensaio_a,
    ensaio_b,
    arquivo_a: str,
    arquivo_b: str,
    caminho: Path,
) -> None:
    duracao_comum = min(ensaio_a.duracao_s, ensaio_b.duracao_s)
    t_pico = localizar_pico(ensaio_a)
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
        label=arquivo_a,
    )
    ax_topo.plot(
        ensaio_b.tempo_s,
        ensaio_b.corrente,
        color=COR_B,
        linewidth=1.4,
        linestyle="--",
        label=arquivo_b,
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
        label=arquivo_a,
    )
    ax_zoom.plot(
        ensaio_b.tempo_s[mascara_b],
        ensaio_b.corrente[mascara_b],
        color=COR_B,
        linewidth=2.0,
        linestyle="--",
        label=arquivo_b,
    )
    ax_zoom.set_title(
        f"Zoom em torno do pico ({t_pico:.1f} s) - regiao usada na comparacao"
    )
    ax_zoom.set_xlabel("Tempo decorrido (s)")
    ax_zoom.set_ylabel("Corrente (A)")
    ax_zoom.grid(True, linestyle="--", alpha=0.35)
    ax_zoom.legend(fontsize=9)

    fig.tight_layout()
    salvar_figura(fig, caminho)


def plotar_timeline(
    detalhes: dict[float, pd.DataFrame], caminho: Path
) -> None:
    tamanhos = sorted(detalhes)
    fig, eixos = plt.subplots(
        len(tamanhos),
        1,
        figsize=(11, 2.4 * len(tamanhos)),
        sharex=True,
        sharey=True,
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
    salvar_figura(fig, caminho, bbox_inches="tight")


def plotar_resumo(resumo: pd.DataFrame, caminho: Path) -> None:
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
    salvar_figura(fig, caminho)


def plotar_mapa(
    detalhes: dict[float, pd.DataFrame], duracao_comum: float, caminho: Path
) -> None:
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
    salvar_figura(fig, caminho)


def _janela_normalizada(ensaio, inicio_s: float, janela_s: float) -> np.ndarray:
    grade = criar_grade(0.0, janela_s)
    janela = interpolar_na_grade(ensaio, grade + inicio_s)
    return normalizar_linhas(janela[None, :])[0]


def plotar_exemplo_alinhamento(
    ensaio_a,
    ensaio_b,
    tabela_5s: pd.DataFrame,
    arquivo_a: str,
    arquivo_b: str,
    caminho: Path,
) -> None:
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
        tempo = criar_grade(0.0, 5.0)
        caminho_otimo = caminho_dtw(serie_a, serie_b)

        ax_curvas = eixos[linha, 0]
        ax_curvas.plot(
            tempo,
            serie_a,
            color=COR_A,
            linewidth=1.8,
            label=arquivo_a,
        )
        ax_curvas.plot(
            tempo,
            serie_b,
            color=COR_B,
            linewidth=1.8,
            linestyle="--",
            label=arquivo_b,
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
        ax_custo.imshow(custo.T, origin="lower", aspect="auto", cmap="magma")
        ax_custo.plot(
            [i for i, _ in caminho_otimo],
            [j for _, j in caminho_otimo],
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
    salvar_figura(fig, caminho)


def gerar_relatorio(
    resumo: pd.DataFrame,
    detalhes: dict[float, pd.DataFrame],
    ensaio_a,
    ensaio_b,
    arquivo_a: str,
    arquivo_b: str,
    titulo: str,
    sufixo: str,
    caminho: Path,
) -> None:
    melhor_media = resumo.loc[resumo["sim_media"].idxmax()]
    pior_media = resumo.loc[resumo["sim_media"].idxmin()]
    janela_exemplo = 5.0 if 5.0 in detalhes else sorted(detalhes)[0]
    tabela_exemplo = detalhes[janela_exemplo]
    momento_pior = tabela_exemplo.loc[tabela_exemplo["similaridade"].idxmin()]
    momento_melhor = tabela_exemplo.loc[
        tabela_exemplo["similaridade"].idxmax()
    ]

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
    janelas_texto = ", ".join(f"{j:.0f}" for j in sorted(detalhes))
    fig_series = f"dtw-janelas-series-{sufixo}.png"
    fig_timeline = f"dtw-janelas-timeline-{sufixo}.png"
    fig_resumo = f"dtw-janelas-resumo-{sufixo}.png"
    fig_mapa = f"dtw-janelas-mapa-{sufixo}.png"
    fig_exemplo = f"dtw-janelas-exemplo-alinhamento-{sufixo}.png"

    html_texto = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>Relatorio DTW em janelas - {html.escape(titulo)}</title>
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
  <div class="subtitulo">{html.escape(titulo)} - comparacao entre duas repeticoes do ensaio</div>
  <p class="meta">Par: {html.escape(arquivo_a)} x {html.escape(arquivo_b)} &nbsp;|&nbsp; Gerado em {data}</p>
</div>

<h2>1. Objetivo</h2>
<p>
Este relatorio mede o quanto duas repeticoes do mesmo ensaio de {html.escape(titulo)}
se parecem ao longo do tempo. Em vez da correlacao de Pearson ponto a ponto, usamos
o <strong>DTW (Dynamic Time Warping)</strong>, que compara a <em>forma</em> das curvas
mesmo quando uma delas esta levemente adiantada ou atrasada. A comparacao e feita em
janelas deslizantes de <strong>{janelas_texto} segundos</strong>.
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
  <li><strong>Par analisado:</strong> {html.escape(arquivo_a)} x {html.escape(arquivo_b)}.</li>
  <li><strong>Janelas:</strong> {janelas_texto} s, deslizando com passo de {PASSO_DESLIZAMENTO_S:.2f} s.</li>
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
  <img src="{fig_series}" alt="Series completas e zoom no pico">
  <div class="legenda">
    <strong>Figura 1.</strong> Series completas de corrente dos dois ensaios e zoom na
    regiao do pico. A faixa clara indica o trecho comum usado nas comparacoes.
  </div>
</div>

<div class="figura">
  <img src="{fig_timeline}" alt="Similaridade ao longo do tempo por janela">
  <div class="legenda">
    <strong>Figura 2.</strong> Similaridade DTW ao longo do tempo para cada tamanho de
    janela. Pontos verdes indicam trechos mais parecidos; pontos vermelhos, trechos mais
    diferentes. A linha tracejada e a media do tamanho de janela correspondente.
  </div>
</div>

<div class="figura">
  <img src="{fig_resumo}" alt="Resumo por tamanho de janela">
  <div class="legenda">
    <strong>Figura 3.</strong> Comparacao entre os tamanhos de janela. As barras mostram
    a media e a mediana; os marcadores indicam os valores minimo e maximo observados.
  </div>
</div>

<div class="figura">
  <img src="{fig_mapa}" alt="Mapa tempo x janela">
  <div class="legenda">
    <strong>Figura 4.</strong> Mapa de calor da similaridade em funcao do tempo (eixo x)
    e do tamanho da janela (eixo y). Regioes verdes concentram os trechos em que as duas
    repeticoes mais concordam.
  </div>
</div>

<div class="figura">
  <img src="{fig_exemplo}" alt="Exemplos de alinhamento DTW">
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
  <li>Com janelas de {janela_exemplo:.0f} s, o trecho <strong>mais parecido</strong> comecou em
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
A analise por DTW mostrou que as duas repeticoes de {html.escape(titulo)} apresentam
similaridade <strong>{resumo['sim_media'].min():.3f} a {resumo['sim_media'].max():.3f}</strong>
(valores medios entre as janelas avaliadas). O uso de janelas deslizantes permite
localizar no tempo os trechos de maior e menor concordancia, o que nao seria possivel
com um unico coeficiente global. Os arquivos CSV gerados permitem reproduzir e auditar
todos os calculos.
</p>

<div class="rodape">
  Analise gerada automaticamente por <code>dtw_janelas.py</code>. Metodo: DTW sobre
  janelas normalizadas, comparadas no mesmo instante. Similaridade = 1 - DTW/(2*sqrt(n)),
  limitada ao intervalo [0, 1].
</div>
</body>
</html>
"""

    caminho.write_text(html_texto, encoding="utf-8")


def main() -> None:
    args = criar_parser(
        "Similaridade por DTW em janelas deslizantes.", precisa_par=True
    ).parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)
    ensaios = carregar_ensaios(cfg.pasta)
    ensaio_a, ensaio_b = selecionar_par(
        ensaios,
        par=tuple(args.par) if args.par else None,
        par_padrao=cfg.par_padrao,
    )
    arquivo_a = ensaio_a.nome
    arquivo_b = ensaio_b.nome
    duracao_comum = min(ensaio_a.duracao_s, ensaio_b.duracao_s)

    pasta_detalhe = destino / "dtw-janelas"
    pasta_detalhe.mkdir(parents=True, exist_ok=True)
    arq_resumo_csv = destino / f"dtw-janelas-resumo-{cfg.sufixo}.csv"
    arq_relatorio = destino / f"relatorio-dtw-janelas-{cfg.sufixo}.html"

    print("=" * 74)
    print(f"Similaridade DTW em janelas deslizantes - {cfg.rotulo}")
    print("=" * 74)
    print(f"Par A : {arquivo_a} ({ensaio_a.duracao_s:.2f} s)")
    print(f"Par B : {arquivo_b} ({ensaio_b.duracao_s:.2f} s)")
    print(f"Duracao comum : {duracao_comum:.2f} s")
    print(f"Janelas       : {', '.join(f'{j:.0f}' for j in JANELAS_S)} s")
    print(f"Passo         : {PASSO_DESLIZAMENTO_S:.2f} s")
    print("=" * 74)

    detalhes, resumo = analisar_janelas(
        ensaio_a, ensaio_b, janelas_s=JANELAS_S, passo_s=PASSO_DESLIZAMENTO_S
    )
    for janela, tabela in detalhes.items():
        salvar_csv(
            tabela, pasta_detalhe / f"detalhe-{janela:.0f}s.csv"
        )
    salvar_csv(resumo, arq_resumo_csv)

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
    arq_series = destino / f"dtw-janelas-series-{cfg.sufixo}.png"
    arq_timeline = destino / f"dtw-janelas-timeline-{cfg.sufixo}.png"
    arq_resumo_png = destino / f"dtw-janelas-resumo-{cfg.sufixo}.png"
    arq_mapa = destino / f"dtw-janelas-mapa-{cfg.sufixo}.png"
    arq_exemplo = (
        destino / f"dtw-janelas-exemplo-alinhamento-{cfg.sufixo}.png"
    )

    plotar_series(ensaio_a, ensaio_b, arquivo_a, arquivo_b, arq_series)
    plotar_timeline(detalhes, arq_timeline)
    plotar_resumo(resumo, arq_resumo_png)
    plotar_mapa(detalhes, duracao_comum, arq_mapa)
    janela_exemplo = 5.0 if 5.0 in detalhes else sorted(detalhes)[0]
    plotar_exemplo_alinhamento(
        ensaio_a,
        ensaio_b,
        detalhes[janela_exemplo],
        arquivo_a,
        arquivo_b,
        arq_exemplo,
    )

    gerar_relatorio(
        resumo,
        detalhes,
        ensaio_a,
        ensaio_b,
        arquivo_a,
        arquivo_b,
        cfg.rotulo,
        cfg.sufixo,
        arq_relatorio,
    )

    print("\nArquivos gerados")
    print("-" * 74)
    print(f"CSV resumo     : {arq_resumo_csv}")
    print(f"CSV detalhes   : {pasta_detalhe}")
    print(f"PNG series     : {arq_series}")
    print(f"PNG timeline   : {arq_timeline}")
    print(f"PNG resumo     : {arq_resumo_png}")
    print(f"PNG mapa       : {arq_mapa}")
    print(f"PNG alinhamento: {arq_exemplo}")
    print(f"Relatorio HTML : {arq_relatorio}")
    print("\nConcluido.")


if __name__ == "__main__":
    main()
