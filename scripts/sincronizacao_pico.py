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

from coffehumi.analises.sincronizacao import calcular_sincronizacao_pico
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.dados import carregar_ensaios, rotulos_ensaios
from coffehumi.graficos import plotar_heatmap, salvar_csv, salvar_figura
from coffehumi.series import (
    JANELA_S,
    PASSO_DESLIZAMENTO_S,
    criar_grade,
    extrair_segmento,
    localizar_pico,
)


def plotar_exemplo(
    ensaio_pico,
    ensaio_alvo,
    resultado: dict[str, float],
    caminho: Path,
    titulo: str,
) -> None:
    grade = criar_grade(0.0, JANELA_S)
    segmento, inicio_segmento = extrair_segmento(
        ensaio_pico,
        resultado["t_pico_a_s"],
        JANELA_S,
    )

    t_pico_alvo = localizar_pico(ensaio_alvo)
    segmento_alvo, inicio_alvo_pico = extrair_segmento(
        ensaio_alvo,
        t_pico_alvo,
        JANELA_S,
    )

    fig, (ax_antes, ax_depois) = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        gridspec_kw={"height_ratios": [1, 1]},
    )

    ax_antes.plot(
        ensaio_pico.tempo_s,
        ensaio_pico.corrente,
        color="#4C72B0",
        linewidth=1.2,
        label=ensaio_pico.nome,
    )
    ax_antes.plot(
        grade + inicio_segmento,
        segmento,
        color="#DD8452",
        linewidth=2.2,
        label="Segmento do pico",
    )
    ax_antes.plot(
        ensaio_alvo.tempo_s,
        ensaio_alvo.corrente,
        color="#55A868",
        linewidth=1.2,
        alpha=0.8,
        label=ensaio_alvo.nome,
    )
    ax_antes.plot(
        grade + inicio_alvo_pico,
        segmento_alvo,
        color="black",
        linewidth=1.6,
        linestyle="--",
        label="Pico do alvo (sem alinhamento)",
    )
    ax_antes.set_title("Antes do alinhamento")
    ax_antes.set_xlabel("Tempo decorrido (s)")
    ax_antes.set_ylabel("Corrente (A)")
    ax_antes.grid(True, linestyle="--", alpha=0.4)
    ax_antes.legend(fontsize=7, ncol=2)

    ax_depois.plot(
        ensaio_alvo.tempo_s,
        ensaio_alvo.corrente,
        color="#55A868",
        linewidth=1.2,
        label=ensaio_alvo.nome,
    )
    ax_depois.plot(
        grade + resultado["inicio_alvo_b_s"],
        segmento,
        color="#DD8452",
        linewidth=2.2,
        label="Segmento do pico alinhado",
    )
    ax_depois.axvspan(
        resultado["inicio_alvo_b_s"],
        resultado["inicio_alvo_b_s"] + JANELA_S,
        color="#DD8452",
        alpha=0.12,
    )
    ax_depois.set_title(
        f"Depois do alinhamento (lag = {resultado['lag_s']:+.2f} s, "
        f"r = {resultado['correlacao']:.3f})"
    )
    ax_depois.set_xlabel("Tempo decorrido (s)")
    ax_depois.set_ylabel("Corrente (A)")
    ax_depois.grid(True, linestyle="--", alpha=0.4)
    ax_depois.legend(fontsize=8)

    fig.suptitle(titulo, fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    salvar_figura(fig, caminho)


def main() -> None:
    args = criar_parser("Sincronizacao pelo pico inicial.").parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)
    ensaios = carregar_ensaios(cfg.pasta)
    rotulos = rotulos_ensaios(ensaios)

    print("=" * 70)
    print(f"Pasta analisada : {cfg.pasta}")
    print(f"Ensaios lidos   : {len(ensaios)}")
    print(f"Segmento do pico: {JANELA_S:.0f} s centrados no pico")
    print(f"Passo           : {PASSO_DESLIZAMENTO_S:.2f} s")
    print("=" * 70)

    resultado = calcular_sincronizacao_pico(ensaios)
    tabela = resultado["tabela"]
    lag_matriz = resultado["lag"]
    corr_matriz = resultado["corr"]

    arq_csv = destino / f"sincronizacao-pico-{cfg.sufixo}.csv"
    salvar_csv(tabela, arq_csv)

    limite_lag = max(1.0, float(np.max(np.abs(lag_matriz))))
    arq_lag = destino / f"sincronizacao-pico-lag-{cfg.sufixo}.png"
    plotar_heatmap(
        lag_matriz,
        rotulos,
        arq_lag,
        f"Lag do alinhamento pelo pico - {cfg.rotulo}",
        rotulo_cor="Lag (s)",
        vmin=-limite_lag,
        vmax=limite_lag,
        formato="+.2f",
        eixo_x="Ensaio alvo",
        eixo_y="Ensaio do pico",
    )

    arq_corr = destino / f"sincronizacao-pico-correlacao-{cfg.sufixo}.png"
    plotar_heatmap(
        corr_matriz,
        rotulos,
        arq_corr,
        f"Correlacao maxima do alinhamento pelo pico - {cfg.rotulo}",
        rotulo_cor="Correlacao de Pearson",
        vmin=-1.0,
        vmax=1.0,
        formato=".2f",
        eixo_x="Ensaio alvo",
        eixo_y="Ensaio do pico",
    )

    melhor = tabela.sort_values("correlacao", ascending=False).iloc[0]
    ensaio_pico = next(e for e in ensaios if e.nome == melhor["ensaio_pico"])
    ensaio_alvo = next(e for e in ensaios if e.nome == melhor["ensaio_alvo"])
    resultado_melhor = {
        "t_pico_a_s": float(melhor["t_pico_s"]),
        "inicio_segmento_a_s": float(melhor["inicio_segmento_s"]),
        "inicio_alvo_b_s": float(melhor["melhor_inicio_alvo_s"]),
        "lag_s": float(melhor["lag_s"]),
        "correlacao": float(melhor["correlacao"]),
    }
    arq_exemplo = destino / f"sincronizacao-pico-exemplo-{cfg.sufixo}.png"
    plotar_exemplo(
        ensaio_pico,
        ensaio_alvo,
        resultado_melhor,
        arq_exemplo,
        f"Exemplo de alinhamento pelo pico - {cfg.rotulo}",
    )

    print(f"\nAlinhamentos calculados : {len(tabela)}")
    print("\nMaiores correlacoes")
    for linha in tabela.sort_values("correlacao", ascending=False).head(5).itertuples():
        print(
            f"  r={linha.correlacao:+.3f} | lag {linha.lag_s:+6.2f} s | "
            f"{linha.ensaio_pico} -> {linha.ensaio_alvo}"
        )

    print("\nMaiores lags absolutos")
    ordenados_lag = tabela.reindex(
        tabela["lag_s"].abs().sort_values(ascending=False).index
    )
    for linha in ordenados_lag.head(5).itertuples():
        print(
            f"  lag {linha.lag_s:+6.2f} s | r={linha.correlacao:+.3f} | "
            f"{linha.ensaio_pico} -> {linha.ensaio_alvo}"
        )

    print(f"\nCSV salvo : {arq_csv}")
    print(f"PNG lag   : {arq_lag}")
    print(f"PNG corr  : {arq_corr}")
    print(f"PNG exemplo: {arq_exemplo}")


if __name__ == "__main__":
    main()
