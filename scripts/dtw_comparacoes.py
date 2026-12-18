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

from coffehumi.analises.dtw_comparacoes import (
    calcular_entre_pesos,
    calcular_repetibilidade,
    resumir_repetibilidade,
)
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.dados import carregar_ensaios, rotulo_peso
from coffehumi.dtw import caminho_dtw, distancia_dtw
from coffehumi.graficos import salvar_csv, salvar_figura
from coffehumi.series import medias_janela_comum


def plotar_repetibilidade(
    linhas: list[dict], resumo: pd.DataFrame, caminho: Path, titulo: str
) -> None:
    if resumo.empty:
        print("[aviso] sem pares de repetibilidade; grafico nao gerado.")
        return

    tabela = pd.DataFrame(linhas)
    posicoes = np.arange(len(resumo))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(
        posicoes,
        resumo["dtw_media"],
        yerr=resumo["dtw_desvio"].fillna(0.0),
        capsize=5,
        color="#4C72B0",
        edgecolor="black",
        alpha=0.85,
        label="DTW media por peso",
    )

    for posicao, peso in zip(posicoes, resumo["peso"]):
        valores = tabela.loc[tabela["peso"] == peso, "distancia_dtw"].to_numpy()
        if len(valores) > 1:
            jitter = np.linspace(-0.08, 0.08, len(valores))
        else:
            jitter = np.zeros(1)
        ax.scatter(
            np.full(len(valores), posicao) + jitter,
            valores,
            color="black",
            s=22,
            zorder=3,
            label="Pares individuais" if posicao == posicoes[0] else None,
        )

    ax.set_xticks(posicoes)
    ax.set_xticklabels([rotulo_peso(p) for p in resumo["peso"]])
    ax.set_title(titulo)
    ax.set_xlabel("Peso")
    ax.set_ylabel("Distancia DTW (A)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)

    fig.tight_layout()
    salvar_figura(fig, caminho)


def plotar_matriz_dtw(
    pesos: list[int],
    matriz: np.ndarray,
    caminho: Path,
    titulo: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    imagem = ax.imshow(matriz, cmap="viridis", vmin=0.0)
    fig.colorbar(imagem, ax=ax, label="Distancia DTW (A)")

    rotulos = [rotulo_peso(p) for p in pesos]
    ax.set_xticks(range(len(pesos)))
    ax.set_xticklabels(rotulos, rotation=45, ha="right")
    ax.set_yticks(range(len(pesos)))
    ax.set_yticklabels(rotulos)
    ax.set_xlabel("Peso")
    ax.set_ylabel("Peso")
    ax.set_title(titulo)

    maior_valor = float(np.nanmax(matriz)) if matriz.size else 0.0
    for i in range(len(pesos)):
        for j in range(len(pesos)):
            cor_texto = "white" if matriz[i, j] > 0.6 * maior_valor else "black"
            ax.text(
                j,
                i,
                f"{matriz[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=cor_texto,
            )

    fig.tight_layout()
    salvar_figura(fig, caminho)


def plotar_alinhamento(
    grade: np.ndarray,
    medias: dict[int, np.ndarray],
    linhas_entre_pesos: list[dict],
    caminho: Path,
    titulo: str,
) -> None:
    if not linhas_entre_pesos:
        print("[aviso] sem pares entre pesos; grafico de alinhamento nao gerado.")
        return

    par = max(linhas_entre_pesos, key=lambda linha: linha["distancia_dtw"])
    peso_a = par["peso_a"]
    peso_b = par["peso_b"]

    serie_a = medias[peso_a]
    serie_b = medias[peso_b]
    caminho_otimo = caminho_dtw(serie_a, serie_b)
    distancia = distancia_dtw(serie_a, serie_b)

    fig, (ax_topo, ax_baixo) = plt.subplots(
        2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [1, 1.4]}
    )

    ax_topo.plot(
        grade,
        serie_a,
        color="#4C72B0",
        linewidth=1.8,
        label=rotulo_peso(peso_a),
    )
    ax_topo.plot(
        grade,
        serie_b,
        color="#DD8452",
        linewidth=1.8,
        linestyle="--",
        label=rotulo_peso(peso_b),
    )
    ax_topo.set_title(
        f"Alinhamento DTW: {rotulo_peso(peso_a)} x {rotulo_peso(peso_b)} "
        f"(DTW = {float(distancia):.2f} A)"
    )
    ax_topo.set_xlabel("Tempo decorrido (s)")
    ax_topo.set_ylabel("Corrente media (A)")
    ax_topo.grid(True, linestyle="--", alpha=0.4)
    ax_topo.legend(fontsize=9)

    custo = (serie_a[:, None] - serie_b[None, :]) ** 2
    ax_baixo.imshow(custo.T, origin="lower", aspect="auto", cmap="magma")
    ax_baixo.plot(
        [i for i, _ in caminho_otimo],
        [j for _, j in caminho_otimo],
        color="cyan",
        linewidth=1.5,
        label="Caminho otimo",
    )
    ax_baixo.set_title("Matriz de custo local e caminho escolhido pelo DTW")
    ax_baixo.set_xlabel(f"Amostras de {rotulo_peso(peso_a)}")
    ax_baixo.set_ylabel(f"Amostras de {rotulo_peso(peso_b)}")
    ax_baixo.legend(fontsize=9)

    fig.suptitle(titulo, fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    salvar_figura(fig, caminho)


def main() -> None:
    args = criar_parser("Comparacoes DTW entre ensaios e pesos.").parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)
    ensaios = carregar_ensaios(cfg.pasta)

    print("=" * 70)
    print(f"Pasta analisada : {cfg.pasta}")
    print(f"Arquivos lidos  : {len(ensaios)}")
    print(f"Pesos encontrados: {[rotulo_peso(p) for p in sorted({e.peso for e in ensaios})]}")
    print("=" * 70)

    print("\n[1] Repetibilidade: DTW entre ensaios do mesmo peso")
    print("-" * 70)
    linhas_repetibilidade = calcular_repetibilidade(ensaios)
    resumo_repetibilidade = resumir_repetibilidade(linhas_repetibilidade)

    if linhas_repetibilidade:
        arq_csv = destino / f"dtw-repetibilidade-{cfg.sufixo}.csv"
        arq_png = destino / f"dtw-repetibilidade-{cfg.sufixo}.png"
        salvar_csv(pd.DataFrame(linhas_repetibilidade), arq_csv)
        plotar_repetibilidade(
            linhas_repetibilidade,
            resumo_repetibilidade,
            arq_png,
            f"Repetibilidade dos ensaios - {cfg.rotulo}",
        )
        for _, linha in resumo_repetibilidade.iterrows():
            desvio = linha["dtw_desvio"]
            desvio_texto = "0.00" if pd.isna(desvio) else f"{desvio:.2f}"
            print(
                f"  {rotulo_peso(int(linha['peso'])):>8} | "
                f"{int(linha['n_pares']):2d} par(es) | "
                f"DTW media {linha['dtw_media']:6.2f} | "
                f"desvio {desvio_texto} | "
                f"faixa {linha['dtw_min']:.2f} a {linha['dtw_max']:.2f}"
            )
        print(f"  CSV salvo : {arq_csv}")
        print(f"  PNG salvo : {arq_png}")
    else:
        print("  Nenhum par de repetibilidade foi calculado.")

    print("\n[2] Serie media de cada peso")
    print("-" * 70)
    grade, medias, janela = medias_janela_comum(ensaios)
    print(f"  Janela comum: 0 a {janela:.1f} s ({grade.size} pontos)")
    for peso in sorted(medias):
        print(
            f"  {rotulo_peso(peso):>8} | "
            f"corrente media {np.nanmean(medias[peso]):5.2f} A"
        )

    print("\n[3] DTW entre as series medias dos pesos")
    print("-" * 70)
    linhas_entre_pesos, matriz, pesos = calcular_entre_pesos(medias)

    if linhas_entre_pesos:
        arq_csv = destino / f"dtw-entre-pesos-{cfg.sufixo}.csv"
        arq_png = destino / f"dtw-matriz-{cfg.sufixo}.png"
        salvar_csv(pd.DataFrame(linhas_entre_pesos), arq_csv)
        plotar_matriz_dtw(
            pesos,
            matriz,
            arq_png,
            f"Matriz DTW entre as series medias - {cfg.rotulo}",
        )
        for linha in linhas_entre_pesos:
            print(
                f"  {rotulo_peso(linha['peso_a']):>8} x "
                f"{rotulo_peso(linha['peso_b']):<8} | "
                f"DTW {linha['distancia_dtw']:7.2f} | "
                f"euclidiana {linha['distancia_euclidiana']:7.2f} | "
                f"razao {linha['razao_dtw_euclidiana']:.3f}"
            )
        print(f"  CSV salvo : {arq_csv}")
        print(f"  PNG salvo : {arq_png}")
    else:
        print("  Sao necessarios pelo menos dois pesos para comparar.")

    print("\n[4] Caminho de alinhamento (par com maior DTW)")
    print("-" * 70)
    arq_alinhamento = destino / f"dtw-alinhamento-{cfg.sufixo}.png"
    plotar_alinhamento(
        grade,
        medias,
        linhas_entre_pesos,
        arq_alinhamento,
        f"Caminho de alinhamento DTW - {cfg.rotulo}",
    )
    if linhas_entre_pesos:
        print(f"  PNG salvo : {arq_alinhamento}")

    print("\n[5] Resumo final")
    print("-" * 70)
    if not resumo_repetibilidade.empty:
        mais_repetivel = resumo_repetibilidade.loc[
            resumo_repetibilidade["dtw_media"].idxmin()
        ]
        print(
            "  Peso mais repetivel: "
            f"{rotulo_peso(int(mais_repetivel['peso']))} "
            f"(DTW media {mais_repetivel['dtw_media']:.2f})"
        )
    if linhas_entre_pesos:
        par_mais_distante = max(
            linhas_entre_pesos, key=lambda linha: linha["distancia_dtw"]
        )
        print(
            "  Par de pesos mais diferente: "
            f"{rotulo_peso(par_mais_distante['peso_a'])} x "
            f"{rotulo_peso(par_mais_distante['peso_b'])} "
            f"(DTW {par_mais_distante['distancia_dtw']:.2f})"
        )

    print("\nConcluido.")


if __name__ == "__main__":
    main()
