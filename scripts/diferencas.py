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

from coffehumi.analises.diferencas import calcular_diferencas, definir_pares
from coffehumi.config import criar_parser, obter_dataset, pasta_saida
from coffehumi.dados import carregar_ensaios, rotulo_peso
from coffehumi.graficos import salvar_figura
from coffehumi.series import medias_janela_comum


def main() -> None:
    args = criar_parser("Diferencas ponto a ponto das medias por peso.").parse_args()
    cfg = obter_dataset(args.dataset)
    destino = pasta_saida(cfg, args.saida)
    ensaios = carregar_ensaios(cfg.pasta)

    grade, medias, _ = medias_janela_comum(ensaios)
    pares = definir_pares(cfg, sorted(medias))
    if not pares:
        raise SystemExit(
            f"Nenhum par de pesos para comparar em {cfg.id}: pesos={sorted(medias)}."
        )
    diferencas = calcular_diferencas(medias, pares)

    n = len(pares)
    fig, eixos = plt.subplots(n, 1, figsize=(11, 2.0 * n), sharex=True, sharey=True)
    if n == 1:
        eixos = [eixos]
    cores = plt.cm.viridis(np.linspace(0.0, 0.9, max(n, 2)))

    for eixo, cor, par in zip(eixos, cores, pares):
        a, b = par
        rotulo = f"{rotulo_peso(a)} - {rotulo_peso(b)}"
        eixo.plot(grade, diferencas[par], color=cor, linewidth=1.8)
        eixo.axhline(0.0, color="black", linewidth=0.9, linestyle="--", alpha=0.7)
        eixo.set_title(rotulo, fontsize=10)
        eixo.set_ylabel("Dif. corrente (A)", fontsize=9)
        eixo.grid(True, linestyle="--", alpha=0.4)

    eixos[-1].set_xlabel("Tempo decorrido (s)")
    fig.suptitle(f"Diferenca ponto a ponto das medias - {cfg.rotulo}", fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
    salvar_figura(fig, destino / f"diferencas-series-{cfg.sufixo}.png")


if __name__ == "__main__":
    main()
