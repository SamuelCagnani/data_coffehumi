from __future__ import annotations

import numpy as np

from coffehumi.analises.diferencas import definir_pares
from coffehumi.dtw import dtw_numpy


def calcular_dtw_series(
    config, medias: dict[int, np.ndarray], custo: str = "l1"
) -> dict:
    pesos = sorted(medias)
    pares = definir_pares(config, pesos)
    caminhos: dict[tuple[int, int], list[tuple[int, int]]] = {}
    distancias: dict[tuple[int, int], float] = {}

    for par in pares:
        a, b = par
        if a not in medias or b not in medias:
            raise ValueError(f"Par ({a}, {b}) requer peso inexistente; pesos={pesos}.")
        _, distancia, caminho = dtw_numpy(medias[a], medias[b], custo=custo)
        caminhos[par] = caminho
        distancias[par] = distancia

    return {"pares": pares, "caminhos": caminhos, "distancias": distancias}
