from __future__ import annotations

import numpy as np

from coffehumi.dados import agrupar_por_peso
from coffehumi.series import PASSO_GRADE_S, criar_grade, interpolar_na_grade


def calcular_medias_por_peso(ensaios, passo_s=PASSO_GRADE_S):
    resultado = {}
    for peso, lista in sorted(agrupar_por_peso(ensaios).items()):
        maior = max(e.duracao_s for e in lista)
        grade = criar_grade(0.0, maior, passo_s)
        matriz = np.vstack([interpolar_na_grade(e, grade) for e in lista])
        com_dado = ~np.all(np.isnan(matriz), axis=0)
        grade, matriz = grade[com_dado], matriz[:, com_dado]
        resultado[peso] = {
            "grade": grade,
            "media": np.nanmean(matriz, axis=0),
            "n": len(lista),
            "duracoes": [e.duracao_s for e in lista],
        }
    return resultado
