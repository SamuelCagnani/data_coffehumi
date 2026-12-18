from __future__ import annotations


def definir_pares(config, pesos):
    if config.pares_diferenca is not None:
        pares = list(config.pares_diferenca)
        for a, b in pares:
            if a not in pesos or b not in pesos:
                raise ValueError(f"Par ({a}, {b}) requer peso inexistente; pesos={pesos}.")
        return pares
    return [(atual, anterior) for anterior, atual in zip(pesos[:-1], pesos[1:])]


def calcular_diferencas(medias, pares):
    return {par: medias[par[0]] - medias[par[1]] for par in pares}
