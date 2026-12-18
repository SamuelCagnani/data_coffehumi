from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import pandas as pd

from coffehumi.analises.pearson_janelas import calcular_estatisticas
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.graficos import salvar_csv


def main() -> None:
    args = criar_parser(
        "Estatisticas da janela deslizante com correlacao de Pearson."
    ).parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)

    arq_resumo = (
        destino / f"janela-deslizante-pearson-resumo-{cfg.sufixo}.csv"
    )
    pasta_detalhe = destino / "janela-deslizante-pearson" / "detalhes"
    arq_saida = (
        destino
        / f"janela-deslizante-pearson-estatisticas-{cfg.sufixo}.csv"
    )

    resumo = pd.read_csv(arq_resumo)
    detalhes: dict[float, pd.DataFrame] = {}
    for janela in resumo["janela_s"]:
        janela_s = float(janela)
        arquivo_detalhe = (
            pasta_detalhe / f"detalhe-{int(janela_s)}s.csv"
        )
        detalhes[janela_s] = pd.read_csv(arquivo_detalhe)

    tabela = calcular_estatisticas(resumo, detalhes)
    salvar_csv(tabela, arq_saida)

    print(tabela.to_string(index=False))
    print(f"\nSalvo em: {arq_saida}")


if __name__ == "__main__":
    main()
