from __future__ import annotations

import numpy as np
import pandas as pd

from coffehumi.dados import Ensaio, agrupar_por_peso


def agregar_por_segundo(ensaio: Ensaio) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "segundo": ensaio.tempo_s.astype(int),
            "corrente": ensaio.corrente,
        }
    )
    agrupado = df.groupby("segundo")["corrente"]
    return pd.DataFrame(
        {
            "corrente_media": agrupado.mean(),
            "corrente_primeiro": agrupado.first(),
        }
    ).reset_index()


def media_entre_ensaios(ensaios, grade, coluna):
    matriz = np.vstack(
        [
            pd.Series(e[coluna].to_numpy(), index=e["segundo"])
            .reindex(grade)
            .to_numpy()
            for e in ensaios
        ]
    )
    return np.nanmean(matriz, axis=0)


def calcular_series(ensaios: list[Ensaio]) -> dict[int, dict]:
    resultado = {}
    for peso, lista in sorted(agrupar_por_peso(ensaios).items()):
        tabelas = [agregar_por_segundo(e) for e in lista]
        menor = min(t["segundo"].max() for t in tabelas)
        grade = np.arange(0, menor + 1)
        resultado[peso] = {
            "grade": grade,
            "media": media_entre_ensaios(tabelas, grade, "corrente_media"),
            "primeiro": media_entre_ensaios(
                tabelas, grade, "corrente_primeiro"
            ),
            "n": len(lista),
        }
    return resultado
