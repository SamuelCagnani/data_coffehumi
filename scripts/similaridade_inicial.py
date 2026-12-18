from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from coffehumi.analises.inicializacao import tabela_similaridade_inicial
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.dados import carregar_ensaios, rotulos_ensaios
from coffehumi.graficos import plotar_heatmap, salvar_csv
from coffehumi.series import JANELA_S


def main() -> None:
    args = criar_parser("Similaridade inicial entre ensaios.").parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)
    ensaios = carregar_ensaios(cfg.pasta)

    matriz, tabela = tabela_similaridade_inicial(ensaios)
    salvar_csv(tabela, destino / f"similaridade-inicial-{cfg.sufixo}.csv")
    plotar_heatmap(
        matriz,
        rotulos_ensaios(ensaios),
        destino / f"similaridade-inicial-{cfg.sufixo}.png",
        f"Similaridade dos primeiros {JANELA_S:.0f} s - {cfg.rotulo}",
        rotulo_cor="Correlacao de Pearson",
    )


if __name__ == "__main__":
    main()
