from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import numpy as np
import pandas as pd

from coffehumi.analises.similaridade_segmentos import (
    calcular_similaridade_segmentos,
)
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.dados import carregar_ensaios, rotulos_ensaios
from coffehumi.graficos import plotar_heatmap, salvar_csv
from coffehumi.series import JANELA_S, PASSO_DESLIZAMENTO_S


def salvar_detalhe(detalhe: dict, pasta_detalhe: Path) -> Path:
    inicios_a = detalhe["inicios_a"]
    inicios_b = detalhe["inicios_b"]
    matriz = detalhe["matriz"]
    inicio_a = np.repeat(inicios_a, inicios_b.size)
    inicio_b = np.tile(inicios_b, inicios_a.size)
    tabela = pd.DataFrame(
        {
            "inicio_a_s": inicio_a,
            "inicio_b_s": inicio_b,
            "lag_s": inicio_b - inicio_a,
            "correlacao": matriz.ravel(),
        }
    )
    caminho = pasta_detalhe / detalhe["nome_arquivo"]
    salvar_csv(tabela, caminho, float_format="%.4f")
    return caminho


def main() -> None:
    args = criar_parser("Similaridade entre segmentos de ensaios.").parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)
    ensaios = carregar_ensaios(cfg.pasta)
    rotulos = rotulos_ensaios(ensaios)

    pasta_detalhe = destino / "similaridade-segmentos"
    pasta_detalhe.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"Pasta analisada : {cfg.pasta}")
    print(f"Ensaios lidos   : {len(ensaios)}")
    print(f"Janela          : {JANELA_S:.0f} s")
    print(f"Passo           : {PASSO_DESLIZAMENTO_S:.2f} s")
    print("=" * 70)

    resultado = calcular_similaridade_segmentos(ensaios)
    tabela_resumo = resultado["tabela"]
    matriz_melhor = resultado["matriz_melhor"]
    for detalhe in resultado["detalhes"]:
        salvar_detalhe(detalhe, pasta_detalhe)

    arq_csv = destino / f"similaridade-segmentos-resumo-{cfg.sufixo}.csv"
    arq_png = destino / f"similaridade-segmentos-resumo-{cfg.sufixo}.png"

    salvar_csv(tabela_resumo, arq_csv)
    plotar_heatmap(
        matriz_melhor,
        rotulos,
        arq_png,
        f"Melhor similaridade entre segmentos de {JANELA_S:.0f} s - {cfg.rotulo}",
        rotulo_cor="Melhor correlacao de Pearson",
        vmin=-1.0,
        vmax=1.0,
        formato=".2f",
    )

    print(f"\nPares comparados : {len(tabela_resumo)}")
    print(f"Detalhes por par  : {pasta_detalhe}")

    print("\nPares com maior similaridade")
    for linha in tabela_resumo.sort_values(
        "melhor_correlacao", ascending=False
    ).head(5).itertuples():
        print(
            f"  {linha.melhor_correlacao:+.3f} | {linha.ensaio_a} x {linha.ensaio_b} | "
            f"lag {linha.lag_s:+.2f} s"
        )

    print("\nPares com menor similaridade")
    for linha in tabela_resumo.sort_values("melhor_correlacao").head(5).itertuples():
        print(
            f"  {linha.melhor_correlacao:+.3f} | {linha.ensaio_a} x {linha.ensaio_b} | "
            f"lag {linha.lag_s:+.2f} s"
        )

    print(f"\nCSV resumo : {arq_csv}")
    print(f"PNG resumo : {arq_png}")


if __name__ == "__main__":
    main()
