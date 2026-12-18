from __future__ import annotations

import numpy as np
from tslearn.metrics import dtw as _tslearn_dtw
from tslearn.metrics import dtw_path as _tslearn_dtw_path


def dtw_numpy(
    a: np.ndarray, b: np.ndarray, custo: str = "l1"
) -> tuple[float, float, list[tuple[int, int]]]:
    """Calcula o DTW entre duas series 1-D com numpy.

    Devolve (custo_total, custo_total / len(caminho), caminho).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("As series nao podem ser vazias.")

    if custo == "l2":
        C = (a[:, None] - b[None, :]) ** 2
    else:
        C = np.abs(a[:, None] - b[None, :])

    D = np.full((n, m), np.inf, dtype=float)
    D[0, 0] = C[0, 0]
    for i in range(1, n):
        D[i, 0] = D[i - 1, 0] + C[i, 0]
    for j in range(1, m):
        D[0, j] = D[0, j - 1] + C[0, j]
    for i in range(1, n):
        for j in range(1, m):
            D[i, j] = C[i, j] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

    i, j = n - 1, m - 1
    caminho = [(i, j)]
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            candidatos = (D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
            passo = int(np.argmin(candidatos))
            if passo == 0:
                i, j = i - 1, j - 1
            elif passo == 1:
                i -= 1
            else:
                j -= 1
        caminho.append((i, j))
    caminho.reverse()

    custo_total = float(D[n - 1, m - 1])
    return custo_total, custo_total / len(caminho), caminho


def distancia_dtw(a, b) -> float:
    return float(_tslearn_dtw(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))


def caminho_dtw(a, b) -> list[tuple[int, int]]:
    caminho, _ = _tslearn_dtw_path(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    )
    return list(caminho)


def distancia_para_similaridade(distancia: float, n_amostras: int) -> float:
    if n_amostras <= 0:
        return 0.0
    return float(np.clip(1.0 - distancia / (2.0 * np.sqrt(n_amostras)), 0.0, 1.0))
