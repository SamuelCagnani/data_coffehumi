from __future__ import annotations

import pandas as pd

from coffehumi.series import matriz_similaridade_inicial


def tabela_similaridade_inicial(ensaios):
    matriz = matriz_similaridade_inicial(ensaios)
    linhas = []
    for i, ensaio_a in enumerate(ensaios):
        for j in range(i + 1, len(ensaios)):
            ensaio_b = ensaios[j]
            linhas.append({
                "ensaio_a": ensaio_a.nome,
                "peso_a": ensaio_a.peso,
                "ensaio_b": ensaio_b.nome,
                "peso_b": ensaio_b.peso,
                "correlacao": float(matriz[i, j]),
            })
    return matriz, pd.DataFrame(linhas)
