# Migração para núcleo compartilhado Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Permitir as mesmas análises para pedra seca, pedra molhada e grão de bico a partir de um núcleo único, sem hardcode de material/condição/par e sem tocar nas saídas antigas.

**Architecture:** Pacote `coffehumi/` com `config.py` (datasets/CLI), `dados.py` (leitura), `series.py`/`dtw.py` (matemática), `graficos.py` (helpers) e `analises/` (funções puras). Scripts finos em `scripts/` recebem `--dataset`/`--par`/`--saida` e gravam em `resultados/<dataset>/`. Pastas brutas são renomeadas com `git mv`; scripts legados continuam funcionando via `comum.py` reexportado.

**Tech Stack:** Python 3, numpy, pandas, matplotlib (Agg), tslearn, scipy, unittest.

---

## Mapa de arquivos

```
medidas-pedras-secas/        (renomeada de medidas-secas/)
medidas-pedras-molhadas/     (renomeada de medidas-molhadas/)
medidas-grao-bico/           (nova)
coffehumi/{__init__,config,dados,series,dtw,graficos}.py
coffehumi/analises/{__init__,series_temporais,diferencas,inicializacao,dtw_comparacoes,dtw_series,
                    dtw_janelas,pearson_janelas,pico_inicial,sincronizacao,
                    similaridade_segmentos,comparativo_media_primeiro}.py
scripts/{series_temporais,diferencas,comparativo_media_primeiro,similaridade_inicial,
         dtw_comparacoes,dtw_series,dtw_janelas,pearson_janelas,pearson_janelas_estatisticas,
         pico_inicial,sincronizacao_pico,similaridade_segmentos}.py
resultados/<dataset.id>/
tests/{test_config,test_dados,test_series,test_dtw,test_graficos,test_analises}.py
```

---

### Task 1: Renomear pastas de medidas

**Files:** Rename `medidas-secas/` → `medidas-pedras-secas/`; `medidas-molhadas/` → `medidas-pedras-molhadas/`

- [ ] **Step 1: Renomear com git mv**

```bash
git mv medidas-secas medidas-pedras-secas
git mv medidas-molhadas medidas-pedras-molhadas
```

- [ ] **Step 2: Rodar testes legados**

```bash
python -m unittest medidas-pedras-molhadas/test_comum.py -v
python -m unittest medidas-pedras-molhadas/dtw-pico-inicial/test_dtw_pico_inicial.py -v
python -m unittest medidas-pedras-molhadas/janela-deslizante-pearson/test_janela_deslizante_pearson.py -v
```

Expected: todos PASS (scripts usam `Path(__file__).parent`, então o rename não quebra).

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "refactor: renomeia pastas de medidas para explicitar pedras"
```

---

### Task 2: `coffehumi/config.py` + testes

**Files:** Create `coffehumi/__init__.py`, `coffehumi/config.py`, `tests/test_config.py`

- [ ] **Step 1: Escrever teste falho** — `tests/test_config.py`

```python
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from coffehumi.config import DATASETS, RAIZ, criar_parser, obter_dataset, pasta_saida


class TestConfig(unittest.TestCase):
    def test_registro_tem_tres_datasets(self):
        self.assertEqual(sorted(DATASETS), ["grao-bico", "pedra-molhada", "pedra-seca"])
        self.assertEqual(obter_dataset("pedra-seca").pasta, RAIZ / "medidas-pedras-secas")
        self.assertEqual(obter_dataset("pedra-molhada").pasta, RAIZ / "medidas-pedras-molhadas")
        self.assertEqual(obter_dataset("grao-bico").pasta, RAIZ / "medidas-grao-bico")

    def test_dataset_desconhecido_falha(self):
        with self.assertRaises(SystemExit) as ctx:
            obter_dataset("nao-existe")
        self.assertIn("nao-existe", str(ctx.exception))

    def test_sufixo_e_rotulo_vem_do_config(self):
        cfg = obter_dataset("grao-bico")
        self.assertEqual(cfg.material, "Grão de Bico")
        self.assertEqual(cfg.sufixo, "grao-bico")
        self.assertEqual(cfg.rotulo, "Grão de Bico")
        self.assertIsNone(cfg.condicao)

    def test_parser_aceita_dataset_saida_e_par(self):
        args = criar_parser("teste", precisa_par=True).parse_args(
            ["--dataset", "grao-bico", "--par", "A.csv", "B.csv"]
        )
        self.assertEqual(args.dataset, "grao-bico")
        self.assertEqual(args.par, ["A.csv", "B.csv"])

    def test_pasta_saida_cria_diretorio(self):
        cfg = obter_dataset("grao-bico")
        with tempfile.TemporaryDirectory() as tmp:
            destino = pasta_saida(cfg, Path(tmp) / "saida")
            self.assertTrue(destino.is_dir())


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Rodar e ver falhar** — `python -m unittest tests.test_config -v`; esperado `ModuleNotFoundError: coffehumi`.

- [ ] **Step 3: Implementar** — `coffehumi/__init__.py` com docstring; `coffehumi/config.py`:

```python
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DatasetConfig:
    id: str
    pasta: Path
    material: str
    condicao: str | None
    sufixo: str
    rotulo: str
    par_padrao: tuple[str, str] | None = None
    pares_diferenca: tuple[tuple[int, int], ...] | None = None


DATASETS: dict[str, DatasetConfig] = {
    "pedra-seca": DatasetConfig(
        "pedra-seca", RAIZ / "medidas-pedras-secas", "Pedra", "Seca",
        "pedra-seca", "Pedra Seca", None, ((100, 0), (200, 0), (200, 100)),
    ),
    "pedra-molhada": DatasetConfig(
        "pedra-molhada", RAIZ / "medidas-pedras-molhadas", "Pedra", "Molhada",
        "pedra-molhada", "Pedra Molhada",
        ("360kgPedraMolhada.csv", "360kgPedraMolhada(2).csv"), None,
    ),
    "grao-bico": DatasetConfig(
        "grao-bico", RAIZ / "medidas-grao-bico", "Grão de Bico", None,
        "grao-bico", "Grão de Bico", None, None,
    ),
}


def obter_dataset(chave: str) -> DatasetConfig:
    try:
        return DATASETS[chave]
    except KeyError as erro:
        opcoes = ", ".join(sorted(DATASETS))
        raise SystemExit(f"Dataset desconhecido: '{chave}'. Opcoes: {opcoes}.") from erro


def criar_parser(descricao: str, precisa_par: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descricao)
    parser.add_argument("--dataset", default="pedra-molhada", choices=sorted(DATASETS))
    parser.add_argument("--saida", type=Path, default=None)
    if precisa_par:
        parser.add_argument("--par", nargs=2, metavar=("A", "B"), default=None)
    return parser


def pasta_saida(config: DatasetConfig, saida: Path | None = None) -> Path:
    destino = Path(saida) if saida is not None else RAIZ / "resultados" / config.id
    destino.mkdir(parents=True, exist_ok=True)
    return destino
```

- [ ] **Step 4: Rodar testes** — `python -m unittest tests.test_config -v`; PASS.
- [ ] **Step 5: Commit** — `git add coffehumi tests/test_config.py && git commit -m "feat(config): adiciona registro de datasets e CLI comum"`

---

### Task 3: `coffehumi/dados.py` + testes

**Files:** Create `coffehumi/dados.py`, `tests/test_dados.py`

- [ ] **Step 1: Escrever teste falho** — `tests/test_dados.py`

```python
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from coffehumi import dados


def criar_ensaio(nome="100kgA.csv", peso=100):
    tempo = np.arange(0.0, 70.0 + 1e-9, 0.05)
    return dados.Ensaio(Path(nome), nome, peso, tempo, 5.0 + np.sin(tempo / 5.0))


class TestDados(unittest.TestCase):
    def test_extrair_peso(self):
        self.assertEqual(dados.extrair_peso("220kgPedraMolhada(2).csv"), 220)
        self.assertIsNone(dados.extrair_peso("resultado.csv"))

    def test_listar_arquivos_ignora_resultados(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            (pasta / "100kgA.csv").write_text("Tempo,Corrente\n")
            (pasta / "100kgB(2).csv").write_text("Tempo,Corrente\n")
            (pasta / "resultado.csv").write_text("x,y\n")
            self.assertEqual(
                [a.name for a in dados.listar_arquivos(pasta)],
                ["100kgA.csv", "100kgB(2).csv"],
            )

    def test_carregar_ensaio_converte_tempo(self):
        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "100kgTeste.csv"
            caminho.write_text("Tempo,Corrente\n00:00:01.000,0.0\n00:00:01.100,1.0\n")
            ensaio = dados.carregar_ensaio(caminho)
            self.assertEqual(ensaio.peso, 100)
            np.testing.assert_allclose(ensaio.tempo_s, [0.0, 0.1])
            np.testing.assert_allclose(ensaio.corrente, [0.0, 1.0])

    def test_agrupar_e_selecionar_par_automatico(self):
        ensaios = [
            criar_ensaio("100kgA.csv", 100), criar_ensaio("100kgB.csv", 100),
            criar_ensaio("200kgA.csv", 200), criar_ensaio("200kgB.csv", 200),
            criar_ensaio("300kgA.csv", 300),
        ]
        grupos = dados.agrupar_por_peso(ensaios)
        self.assertEqual(len(grupos[100]), 2)
        a, b = dados.selecionar_par(ensaios)
        self.assertEqual({a.nome, b.nome}, {"200kgA.csv", "200kgB.csv"})

    def test_selecionar_par_sem_repeticao_falha(self):
        ensaios = [criar_ensaio("100kgA.csv"), criar_ensaio("200kgA.csv", 200)]
        with self.assertRaises(ValueError) as ctx:
            dados.selecionar_par(ensaios)
        self.assertIn("--par", str(ctx.exception))

    def test_rotulos_ensaios(self):
        ensaios = [criar_ensaio("0kgA.csv", 0), criar_ensaio("100kgA.csv", 100),
                   criar_ensaio("100kgB.csv", 100)]
        self.assertEqual(dados.rotulos_ensaios(ensaios), ["vazio #1", "100 kg #1", "100 kg #2"])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Rodar e ver falhar** — `python -m unittest tests.test_dados -v`.
- [ ] **Step 3: Implementar** — migrar `Ensaio`, `rotulo_peso`, `extrair_peso`, `_chave_ordenacao`, `listar_arquivos`, `carregar_ensaio`, `carregar_ensaios`, `rotulos_ensaios` de `medidas-pedras-molhadas/comum.py` para `coffehumi/dados.py` (sem `PASTA_PADRAO`). Adicionar:

```python
def agrupar_por_peso(ensaios: list[Ensaio]) -> dict[int, list[Ensaio]]:
    grupos: dict[int, list[Ensaio]] = {}
    for ensaio in ensaios:
        grupos.setdefault(ensaio.peso, []).append(ensaio)
    return grupos


def selecionar_par(
    ensaios: list[Ensaio],
    par: tuple[str, str] | None = None,
    par_padrao: tuple[str, str] | None = None,
) -> tuple[Ensaio, Ensaio]:
    if par is not None:
        por_nome = {ensaio.nome: ensaio for ensaio in ensaios}
        faltando = [nome for nome in par if nome not in por_nome]
        if faltando:
            raise ValueError(f"Arquivos do par nao encontrados: {faltando}.")
        return por_nome[par[0]], por_nome[par[1]]
    if par_padrao is not None:
        return selecionar_par(ensaios, par=par_padrao)
    grupos = agrupar_por_peso(ensaios)
    candidatos = [peso for peso in sorted(grupos) if len(grupos[peso]) >= 2]
    if not candidatos:
        raise ValueError(
            "Nao ha peso com duas repeticoes para escolher um par automatico; "
            "passe --par A.csv B.csv."
        )
    escolhido = candidatos[-1]
    return grupos[escolhido][0], grupos[escolhido][1]
```

Manter constantes `PADRAO_CSV`, `SEPARADOR`, `COLUNA_TEMPO`, `COLUNA_CORRENTE`, `FORMATO_TEMPO`.

- [ ] **Step 4: Rodar testes** — `python -m unittest tests.test_dados -v`; PASS.
- [ ] **Step 5: Commit** — `git add coffehumi/dados.py tests/test_dados.py && git commit -m "refactor(dados): migra leitura de ensaios para o nucleo"`

---

### Task 4: `coffehumi/series.py` + testes

**Files:** Create `coffehumi/series.py`, `tests/test_series.py`

- [ ] **Step 1: Escrever teste falho** — `tests/test_series.py`

```python
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from coffehumi import dados, series


def criar_ensaio(nome="100kgA.csv", peso=100, duracao_s=70.0, deslocamento_s=0.0, pico_s=20.0):
    tempo = np.arange(0.0, duracao_s + 1e-9, series.PASSO_GRADE_S)
    t = tempo - deslocamento_s
    corrente = (
        5.0 + 0.04 * t
        + 0.6 * np.exp(-((t - 4.3) ** 2) / 0.6)
        + 1.5 * np.exp(-((t - 9.1) ** 2) / 1.1)
        + 3.0 * np.exp(-((t - pico_s) ** 2) / 1.3)
        + 1.1 * np.exp(-((t - 23.7) ** 2) / 0.5)
        + 2.2 * np.exp(-((t - 37.4) ** 2) / 2.0)
        + 0.8 * np.exp(-((t - 51.2) ** 2) / 0.9)
    )
    return dados.Ensaio(Path(nome), nome, peso, tempo, corrente)


class TestSeries(unittest.TestCase):
    def test_correlacao_identica(self):
        sinal = np.sin(np.linspace(0.0, 10.0, 101))
        self.assertAlmostEqual(series.correlacao_pearson(sinal, sinal), 1.0, places=6)

    def test_janela_plana_nao_gera_nan(self):
        tempo = np.arange(0.0, 30.0 + 1e-9, series.PASSO_GRADE_S)
        ensaio = dados.Ensaio(Path("100kgPlano.csv"), "100kgPlano.csv", 100, tempo, np.full_like(tempo, 5.0))
        inicios, janelas = series.normalizar_janelas(ensaio)
        self.assertGreater(len(inicios), 0)
        self.assertTrue(np.all(np.isfinite(janelas)))

    def test_comparar_segmentos_encontra_lag(self):
        origem = criar_ensaio(deslocamento_s=0.0)
        deslocada = criar_ensaio("100kgB.csv", deslocamento_s=8.0)
        inicios_a, inicios_b, matriz = series.comparar_segmentos(origem, deslocada)
        i, j = np.unravel_index(int(np.argmax(matriz)), matriz.shape)
        self.assertAlmostEqual(inicios_b[j] - inicios_a[i], 8.0, delta=0.3)

    def test_alinhar_pico_recupera_lag(self):
        origem = criar_ensaio(deslocamento_s=0.0)
        deslocada = criar_ensaio("100kgB.csv", deslocamento_s=8.0)
        resultado = series.alinhar_pico(origem, deslocada)
        self.assertAlmostEqual(resultado["t_pico_a_s"], 20.0, delta=0.2)
        self.assertAlmostEqual(resultado["lag_s"], 8.0, delta=0.3)
        self.assertGreater(resultado["correlacao"], 0.99)

    def test_localizar_pico_inicial(self):
        tempo = np.arange(0.0, 60.0 + 1e-9, series.PASSO_GRADE_S)
        corrente = 5.0 + 2.0 * np.exp(-((tempo - 1.25) ** 2) / 0.02) + 3.0 * np.exp(-((tempo - 20.0) ** 2) / 8.0)
        ensaio = dados.Ensaio(Path("220kgTeste.csv"), "220kgTeste.csv", 220, tempo, corrente)
        self.assertAlmostEqual(series.localizar_pico_inicial(ensaio), 1.25, delta=0.1)

    def test_medias_janela_comum(self):
        a = criar_ensaio(duracao_s=70.0)
        b = criar_ensaio("100kgB.csv", duracao_s=70.0)
        c = criar_ensaio("200kgA.csv", 200, duracao_s=50.0)
        grade, medias, janela = series.medias_janela_comum([a, b, c])
        self.assertAlmostEqual(janela, 50.0)
        self.assertEqual(sorted(medias), [100, 200])
        self.assertEqual(medias[100].shape, grade.shape)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Rodar e ver falhar** — `python -m unittest tests.test_series -v`.
- [ ] **Step 3: Implementar** — migrar o restante de `medidas-pedras-molhadas/comum.py` (`PASSO_GRADE_S`, `JANELA_S`, `PASSO_DESLIZAMENTO_S`, `JANELA_SUAVIZACAO_PICO_S`, `criar_grade`, `interpolar_na_grade`, `normalizar_linhas`, `correlacao_pearson`, `matriz_pearson`, `normalizar_janelas`, `comparar_segmentos`, `matriz_similaridade_inicial`, `localizar_pico`, `localizar_pico_inicial`, `extrair_segmento`, `alinhar_pico`). Adicionar:

```python
def medias_janela_comum(
    ensaios: list[Ensaio], passo_s: float = PASSO_GRADE_S
) -> tuple[np.ndarray, dict[int, np.ndarray], float]:
    if not ensaios:
        raise ValueError("Lista de ensaios vazia.")
    janela = float(min(ensaio.duracao_s for ensaio in ensaios))
    grade = np.arange(0.0, janela, passo_s)
    grupos = agrupar_por_peso(ensaios)
    medias: dict[int, np.ndarray] = {}
    for peso, lista in sorted(grupos.items()):
        matriz = np.vstack([interpolar_na_grade(e, grade) for e in lista])
        medias[peso] = np.nanmean(matriz, axis=0)
    return grade, medias, janela
```

Extrair o cálculo de suavização repetido para `_serie_suavizada(ensaio, janela_suavizacao_s)`.

- [ ] **Step 4: Rodar testes** — `python -m unittest tests.test_series -v`; PASS.
- [ ] **Step 5: Commit** — `git add coffehumi/series.py tests/test_series.py && git commit -m "refactor(series): migra utilitarios de series para o nucleo"`

---

### Task 5: `coffehumi/dtw.py`, `coffehumi/graficos.py` + testes

**Files:** Create `coffehumi/dtw.py`, `coffehumi/graficos.py`, `tests/test_dtw.py`, `tests/test_graficos.py`

- [ ] **Step 1: Escrever testes falhos**

`tests/test_dtw.py`:

```python
from __future__ import annotations

import unittest

import numpy as np

from coffehumi import dtw


class TestDtw(unittest.TestCase):
    def test_dtw_numpy_series_iguais(self):
        a = np.sin(np.linspace(0.0, 6.0, 61))
        custo, distancia, caminho = dtw.dtw_numpy(a, a)
        self.assertAlmostEqual(custo, 0.0)
        self.assertAlmostEqual(distancia, 0.0)
        self.assertEqual(caminho[0], (0, 0))
        self.assertEqual(caminho[-1], (60, 60))

    def test_tslearn_simetrico_e_zero_para_iguais(self):
        a = np.sin(np.linspace(0.0, 6.0, 61))
        b = np.sin(np.linspace(0.0, 6.0, 61) + 0.4)
        self.assertAlmostEqual(dtw.distancia_dtw(a, a), 0.0, places=9)
        self.assertAlmostEqual(dtw.distancia_dtw(a, b), dtw.distancia_dtw(b, a), places=9)
        self.assertGreater(dtw.distancia_dtw(a, b), 0.0)

    def test_caminho_dtw_extremos(self):
        caminho = dtw.caminho_dtw(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 2.5, 3.5, 4.0]))
        self.assertEqual(caminho[0], (0, 0))
        self.assertEqual(caminho[-1], (3, 4))

    def test_similaridade(self):
        self.assertAlmostEqual(dtw.distancia_para_similaridade(0.0, 101), 1.0)
        self.assertAlmostEqual(dtw.distancia_para_similaridade(999.0, 101), 0.0)
        self.assertEqual(dtw.distancia_para_similaridade(1.0, 0), 0.0)

    def test_vazias_falham(self):
        with self.assertRaises(ValueError):
            dtw.dtw_numpy(np.array([]), np.array([1.0]))


if __name__ == "__main__":
    unittest.main()
```

`tests/test_graficos.py`:

```python
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from coffehumi import graficos


class TestGraficos(unittest.TestCase):
    def test_salvar_csv_cria_diretorio(self):
        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "sub" / "saida.csv"
            graficos.salvar_csv(pd.DataFrame({"x": [1.0]}), caminho)
            self.assertTrue(caminho.exists())

    def test_plotar_heatmap_salva_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "heat.png"
            graficos.plotar_heatmap(np.eye(2), ["A", "B"], caminho, "Teste", rotulo_cor="Cor")
            self.assertGreater(caminho.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Rodar e ver falhar** — `python -m unittest tests.test_dtw tests.test_graficos -v`.
- [ ] **Step 3: Implementar `dtw.py`**

Mover de `medidas-pedras-molhadas/plot-dtw-series.py` a função `dtw()` renomeada para `dtw_numpy`, mantendo a assinatura `(a, b, custo="l1") -> (custo_total, distancia, caminho)`. Adicionar wrappers:

```python
from tslearn.metrics import dtw as _tslearn_dtw
from tslearn.metrics import dtw_path as _tslearn_dtw_path


def distancia_dtw(a: np.ndarray, b: np.ndarray) -> float:
    return float(_tslearn_dtw(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))


def caminho_dtw(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int]]:
    caminho, _ = _tslearn_dtw_path(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return list(caminho)


def distancia_para_similaridade(distancia: float, n_amostras: int) -> float:
    if n_amostras <= 0:
        return 0.0
    return float(np.clip(1.0 - distancia / (2.0 * np.sqrt(n_amostras)), 0.0, 1.0))
```

- [ ] **Step 4: Implementar `graficos.py`**

`DPI = 150`; `matplotlib.use("Agg")`; `salvar_csv(tabela, caminho, float_format="%.6f")` criando diretório pai; `salvar_figura(fig, caminho, bbox_inches=None)` salvando com `DPI` e fechando; `plotar_heatmap(matriz, rotulos, caminho, titulo, rotulo_cor="Valor", vmin=-1.0, vmax=1.0, formato=".2f", eixo_x="Ensaio", eixo_y="Ensaio")` unificando os heatmaps duplicados (imshow coolwarm, anota valores, `salvar_figura`).

- [ ] **Step 5: Rodar testes** — `python -m unittest tests.test_dtw tests.test_graficos -v`; PASS.
- [ ] **Step 6: Commit** — `git add coffehumi/dtw.py coffehumi/graficos.py tests/test_dtw.py tests/test_graficos.py && git commit -m "feat(core): adiciona DTW e helpers de graficos"`

---

### Task 6: Compatibilidade do legado

**Files:** Modify `medidas-pedras-molhadas/comum.py`

- [ ] **Step 1: Substituir por reexport**

`comum.py` passa a inserir a raiz no `sys.path` e reexportar das novas modules todos os nomes usados pelos scripts legados (`Ensaio`, constantes de dados/series, funções de dados/series, `DPI`). Manter apenas no legado:

```python
PASTA_PADRAO = Path(__file__).resolve().parent


def sufixo_figura(pasta: Path) -> str:
    nome = pasta.name.lower()
    if "molhada" in nome:
        return "molhada"
    if "seca" in nome:
        return "seca"
    return re.sub(r"\W+", "-", pasta.name)


def nome_amigavel(pasta: Path) -> str:
    if "molhada" in pasta.name.lower():
        return "Pedra Molhada"
    if "seca" in pasta.name.lower():
        return "Pedra Seca"
    return pasta.name
```

- [ ] **Step 2: Rodar testes legados** (os três comandos da Task 1); PASS.
- [ ] **Step 3: Commit** — `git add medidas-pedras-molhadas/comum.py && git commit -m "refactor(legado): reexporta comum a partir do nucleo"`

---

### Task 7: Análises simples + scripts

**Files:** Create `coffehumi/analises/__init__.py`, `series_temporais.py`, `diferencas.py`, `inicializacao.py`, `scripts/series_temporais.py`, `scripts/diferencas.py`, `scripts/similaridade_inicial.py`; Test: `tests/test_analises.py`

- [ ] **Step 1: Criar testes** em `tests/test_analises.py` cobrindo:
  - `series_temporais.calcular_medias_por_peso(ensaios)` retorna `{peso: {"grade", "media", "n", "duracoes"}}` com grade até a maior duração do peso e `nanmean` ponto a ponto (lógica de `plot-series-temporais-media.py`).
  - `diferencas.definir_pares(cfg, pesos)`: usa `cfg.pares_diferenca` se definido (pedra seca `[(100,0),(200,0),(200,100)]`, erro se peso faltar) e senão pares consecutivos (grão de bico `[(200,100),(300,200)]`). `calcular_diferencas(medias, pares)` devolve `{par: media[a]-media[b]}`.
  - `inicializacao.tabela_similaridade_inicial(ensaios)` devolve `(matriz, DataFrame)` com colunas `ensaio_a,peso_a,ensaio_b,peso_b,correlacao` e diagonal 1.

```python
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from coffehumi import config, dados, series
from coffehumi.analises import diferencas, inicializacao, series_temporais


def criar_ensaio(nome, peso, duracao_s=40.0, deslocamento_s=0.0):
    tempo = np.arange(0.0, duracao_s + 1e-9, series.PASSO_GRADE_S)
    t = tempo - deslocamento_s
    corrente = 5.0 + 0.04 * t + 2.0 * np.exp(-((t - 10.0) ** 2) / 1.0)
    return dados.Ensaio(Path(nome), nome, peso, tempo, corrente)


class TestAnalisesSimples(unittest.TestCase):
    def test_series_temporais(self):
        r = series_temporais.calcular_medias_por_peso(
            [criar_ensaio("100kgA.csv", 100), criar_ensaio("100kgB.csv", 100, 50.0),
             criar_ensaio("200kgA.csv", 200, 30.0)]
        )
        self.assertEqual(r[100]["n"], 2)
        self.assertAlmostEqual(float(r[100]["grade"][-1]), 50.0, delta=series.PASSO_GRADE_S)

    def test_diferencas(self):
        cfg_seca = config.obter_dataset("pedra-seca")
        self.assertEqual(diferencas.definir_pares(cfg_seca, [0, 100, 200]),
                         [(100, 0), (200, 0), (200, 100)])
        cfg_gb = config.obter_dataset("grao-bico")
        self.assertEqual(diferencas.definir_pares(cfg_gb, [100, 200, 300]),
                         [(200, 100), (300, 200)])
        resultado = diferencas.calcular_diferencas(
            {100: np.array([1.0, 2.0]), 200: np.array([3.0, 5.0])}, [(200, 100)]
        )
        np.testing.assert_allclose(resultado[(200, 100)], [2.0, 3.0])

    def test_inicializacao(self):
        matriz, tabela = inicializacao.tabela_similaridade_inicial(
            [criar_ensaio("100kgA.csv", 100), criar_ensaio("100kgB.csv", 100),
             criar_ensaio("200kgA.csv", 200, deslocamento_s=5.0)]
        )
        np.testing.assert_allclose(np.diag(matriz), 1.0)
        self.assertEqual(len(tabela), 3)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Rodar e ver falhar** — `python -m unittest tests.test_analises -v`.
- [ ] **Step 3: Implementar módulos**

`coffehumi/analises/__init__.py`: docstring. `series_temporais.py`:

```python
from coffehumi.dados import Ensaio, agrupar_por_peso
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
            "grade": grade, "media": np.nanmean(matriz, axis=0),
            "n": len(lista), "duracoes": [e.duracao_s for e in lista],
        }
    return resultado
```

`diferencas.py`:

```python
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
```

`inicializacao.py`: usa `series.matriz_similaridade_inicial` e monta o DataFrame de pares `i < j` (mesmo formato de `analise-inicializacao.py::salvar_csv`).

- [ ] **Step 4: Criar scripts** — cada um com padrão:

```python
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

args = criar_parser("...").parse_args()
cfg = obter_dataset(args.dataset)
destino = pasta_saida(cfg, args.saida)
ensaios = carregar_ensaios(cfg.pasta)
```

- `series_temporais.py`: plotagem equivalente a `plot-series-temporais-media.py` usando `resultado[peso]`, título com `cfg.rotulo`, saída `destino / f"series-temporais-media-{cfg.sufixo}.png"`.
- `diferencas.py`: usa `medias_janela_comum`, `definir_pares`, `calcular_diferencas`; plotagem equivalente a `plot-diferencas-series.py`; saída `destino / f"diferencas-series-{cfg.sufixo}.png"`.
- `similaridade_inicial.py`: usa `tabela_similaridade_inicial`, `salvar_csv` e `graficos.plotar_heatmap(matriz, rotulos_ensaios(ensaios), ..., rotulo_cor="Correlacao de Pearson")`; saídas `similaridade-inicial-{cfg.sufixo}.csv/.png`.

- [ ] **Step 5: Rodar** `python -m unittest tests.test_analises -v` e os três scripts com `--dataset pedra-molhada --saida /tmp/coffehumi-teste`; PASS e arquivos gerados.
- [ ] **Step 6: Commit** — `git add coffehumi/analises scripts tests/test_analises.py && git commit -m "feat(analises): migra series medias, diferencas e similaridade inicial"`

---

### Task 8: DTW entre séries (`dtw_comparacoes`, `dtw_series`)

**Files:** Create `coffehumi/analises/dtw_comparacoes.py`, `dtw_series.py`, `scripts/dtw_comparacoes.py`, `scripts/dtw_series.py`; add tests to `tests/test_analises.py`

- [ ] **Step 1: Adicionar testes**
  - `dtw_comparacoes.calcular_repetibilidade(ensaios)` → lista `{peso, ensaio_a, ensaio_b, distancia_dtw}` para pares do mesmo peso; `resumir_repetibilidade(linhas)` → DataFrame com `n_pares,dtw_media,dtw_desvio,dtw_min,dtw_max` por peso.
  - `dtw_comparacoes.calcular_entre_pesos(medias)` → `(linhas, matriz_simetrica_diag_zero, pesos)` com `distancia_dtw, distancia_euclidiana, razao_dtw_euclidiana`.
  - `dtw_series.calcular_dtw_series(cfg, medias)` → `{"pares", "caminhos", "distancias"}` usando `definir_pares`.

- [ ] **Step 2: Implementar módulos**
  - `dtw_comparacoes.py`: copiar lógica de `calcular_repetibilidade`, `resumir_repetibilidade` e `calcular_entre_pesos` de `medidas-pedras-molhadas/dtw-comparacoes.py`, mas operando sobre `list[Ensaio]`/`medias` (grade comum via `series.medias_janela_comum`) e usando `dtw.distancia_dtw`.
  - `dtw_series.py`: usa `dtw.dtw_numpy` e `diferencas.definir_pares`.

- [ ] **Step 3: Criar scripts**
  - `scripts/dtw_comparacoes.py`: migrar plotagens `plotar_repetibilidade`, `plotar_matriz_dtw`, `plotar_alinhamento` de `medidas-pedras-molhadas/dtw-comparacoes.py`; trocar globais `PASTA`/`sufixo_figura`/`nome_amigavel` por `cfg.rotulo`/`cfg.sufixo`/`destino`; saídas `dtw-repetibilidade-*`, `dtw-entre-pesos-*`, `dtw-matriz-*`, `dtw-alinhamento-*` em `destino`.
  - `scripts/dtw_series.py`: migrar `figura_diferencas`, `figura_alinhamento`, `figura_distancias` de `medidas-pedras-molhadas/plot-dtw-series.py`; mesma parametrização; saídas `dtw-diferencas-*`, `dtw-alinhamento-*`, `dtw-distancias-*` em `destino`.

- [ ] **Step 4: Rodar** testes + `scripts/dtw_comparacoes.py` e `scripts/dtw_series.py` em `pedra-molhada`; PASS.
- [ ] **Step 5: Commit** — `git add coffehumi/analises/dtw_comparacoes.py coffehumi/analises/dtw_series.py scripts/dtw_comparacoes.py scripts/dtw_series.py tests/test_analises.py && git commit -m "feat(dtw): migra DTW de series completas"`

---

### Task 9: Janelas deslizantes — DTW e Pearson

**Files:** Create `coffehumi/analises/dtw_janelas.py`, `pearson_janelas.py`, `scripts/dtw_janelas.py`, `scripts/pearson_janelas.py`, `scripts/pearson_janelas_estatisticas.py`; add tests

- [ ] **Step 1: Adicionar testes**
  - `dtw_janelas.comparar_mesmo_instante(a, b, 5.0)` → DataFrame com `inicio_s, fim_s, n_amostras, distancia_dtw, similaridade`; séries iguais dão `similaridade == 1`.
  - `dtw_janelas.resumir(tabela, janela_s, passo_s, arquivo_a, arquivo_b)` → dict com `arquivo_a, arquivo_b, janela_s, passo_s, n_janelas, sim_media, sim_mediana, sim_desvio, sim_min, sim_min_inicio_s, sim_max, sim_max_inicio_s, dtw_media, dtw_mediana`.
  - `dtw_janelas.analisar_janelas(a, b)` → `(detalhes: dict[janela, DataFrame], resumo: DataFrame)`.
  - `pearson_janelas.comparar_mesmo_instante`, `resumir` (chaves `correlacao_*` + `arquivo_a/b` + `janela_s/passo_s/n_janelas`), `analisar_janelas`, `moda_kde`, `moda_arredondada`, `calcular_estatisticas(resumo, detalhes)`.

- [ ] **Step 2: Implementar módulos**
  - `dtw_janelas.py`: migrar `comparar_mesmo_instante` e `resumir` de `medidas-pedras-molhadas/dtw-janelas.py`; trocar globais por parâmetros (`arquivo_a`, `arquivo_b`, `passo_s`), usar `dtw.distancia_dtw`/`distancia_para_similaridade`; adicionar `analisar_janelas` com `JANELAS_S = (3.0, 5.0, 7.0, 10.0)`.
  - `pearson_janelas.py`: migrar de `janela-deslizante-pearson.py` e `janela-deslizante-pearson-estatisticas.py`; `resumir` também recebe `passo_s`, `arquivo_a`, `arquivo_b`; `calcular_estatisticas` recebe `detalhes: dict[float, DataFrame]` em vez de ler arquivos.

- [ ] **Step 3: Criar scripts** — migrar funções de plotagem/relatório dos scripts antigos, removendo constantes `PASTA`, `ARQUIVO_A`, `ARQUIVO_B`, `SUFIXO`, `PASTA_DETALHE`, `ARQ_RESUMO_CSV`, `ARQ_RELATORIO`:
  - `scripts/dtw_janelas.py`: `--par` opcional; seleciona par com `dados.selecionar_par(ensaios, par=args.par, par_padrao=cfg.par_padrao)`; detalhes em `destino/"dtw-janelas"/detalhe-Ns.csv`; resumo em `destino/f"dtw-janelas-resumo-{cfg.sufixo}.csv"`; figuras e HTML (título/subtítulo com `cfg.rotulo` e nomes dos ensaios) em `destino`.
  - `scripts/pearson_janelas.py`: mesmo padrão; detalhes em `destino/"janela-deslizante-pearson"/"detalhes"`, resumo `janela-deslizante-pearson-resumo-{cfg.sufixo}.csv`, figuras `janela-deslizante-pearson-*-{cfg.sufixo}.png`; passar `nome_a`/`nome_b` para `plotar_exemplo_correlacao`.
  - `scripts/pearson_janelas_estatisticas.py`: lê resumo/detalhes de `destino`, chama `calcular_estatisticas`, salva `janela-deslizante-pearson-estatisticas-{cfg.sufixo}.csv`.

- [ ] **Step 4: Rodar** testes + os três scripts em `pedra-molhada`; PASS.
- [ ] **Step 5: Commit** — `git add coffehumi/analises scripts tests/test_analises.py && git commit -m "feat(janelas): migra DTW e Pearson em janelas deslizantes"`

---

### Task 10: Pico inicial, sincronização e segmentos

**Files:** Create `coffehumi/analises/pico_inicial.py`, `sincronizacao.py`, `similaridade_segmentos.py`, `scripts/pico_inicial.py`, `scripts/sincronizacao_pico.py`, `scripts/similaridade_segmentos.py`; add tests

- [ ] **Step 1: Adicionar testes**
  - `pico_inicial.calcular_matrizes(ensaios)` → `{"recortes", "pares", "distancias", "similaridades"}`; diag distâncias 0, similaridades 1, matrizes simétricas, `pares` com 3 linhas para 3 ensaios, recorte normalizado com 101 amostras.
  - `sincronizacao.calcular_sincronizacao_pico(ensaios)` → `{"tabela", "lag", "corr"}`; lag simétrico/zero para ensaios iguais e `corr` com diagonal 1 e off-diagonal 1.
  - `similaridade_segmentos.calcular_similaridade_segmentos(ensaios)` → `{"tabela", "matriz_melhor", "detalhes"}`; par idêntico tem `melhor_correlacao == 1`, matriz n×n, um detalhe por par.

- [ ] **Step 2: Implementar módulos**
  - `pico_inicial.py`: mover de `dtw-pico-inicial/dtw-pico-inicial.py` `preparar_recortes`, `calcular_matrizes`, `tabela_picos`, `matriz_com_rotulos`; usar `series.localizar_pico_inicial`, `series.extrair_segmento`, `series.normalizar_linhas`, `dtw.distancia_dtw`, `dtw.caminho_dtw`, `dtw.distancia_para_similaridade`, `series.PASSO_GRADE_S`.
  - `sincronizacao.py`: mover loop de `sincronizacao-pico.py::main` para `calcular_sincronizacao_pico`, usando `series.alinhar_pico`.
  - `similaridade_segmentos.py`: mover loop de `similaridade-segmentos.py::main`; retornar tabela, `matriz_melhor` e detalhes `{nome_arquivo, inicios_a, inicios_b, matriz}`; manter `nome_seguro`.

- [ ] **Step 3: Criar scripts** — migrar plotagens dos scripts antigos usando `cfg.rotulo`, `cfg.sufixo`, `destino` e `graficos.plotar_heatmap`:
  - `pico_inicial.py`: saídas `picos-iniciais-*`, `pares-dtw-*`, `matriz-distancias-*`, `matriz-similaridade-*`, `dtw-pico-inicial-matriz-*.png`, `dtw-pico-inicial-recortes-*.png`.
  - `sincronizacao_pico.py`: CSV `sincronizacao-pico-*`, mapas de lag/correlação e exemplo do par de maior correlação.
  - `similaridade_segmentos.py`: detalhes em `destino/"similaridade-segmentos"/`, resumo CSV/PNG `similaridade-segmentos-resumo-*`.

- [ ] **Step 4: Rodar** testes + os três scripts em `pedra-molhada`; PASS.
- [ ] **Step 5: Commit** — `git add coffehumi/analises scripts tests/test_analises.py && git commit -m "feat(pico): migra pico inicial, sincronizacao e similaridade de segmentos"`

---

### Task 11: Comparativo média × primeiro valor

**Files:** Create `coffehumi/analises/comparativo_media_primeiro.py`, `scripts/comparativo_media_primeiro.py`; add test

- [ ] **Step 1: Adicionar teste** em `tests/test_analises.py`: `agregar_por_segundo(Ensaio(tempo=[0,0.5,1.0,1.5], corrente=[1,3,5,7]))` → `segundo=[0,1]`, `corrente_media=[2,6]`, `corrente_primeiro=[1,5]`.

- [ ] **Step 2: Implementar módulo** — mover lógica de `plot-comparativo-media-primeiro.py`:

```python
def agregar_por_segundo(ensaio: Ensaio) -> pd.DataFrame:
    df = pd.DataFrame({"segundo": ensaio.tempo_s.astype(int), "corrente": ensaio.corrente})
    agrupado = df.groupby("segundo")["corrente"]
    return pd.DataFrame({
        "corrente_media": agrupado.mean(),
        "corrente_primeiro": agrupado.first(),
    }).reset_index()


def media_entre_ensaios(ensaios, grade, coluna):
    matriz = np.vstack([
        pd.Series(e[coluna].to_numpy(), index=e["segundo"]).reindex(grade).to_numpy()
        for e in ensaios
    ])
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
            "primeiro": media_entre_ensaios(tabelas, grade, "corrente_primeiro"),
            "n": len(lista),
        }
    return resultado
```

- [ ] **Step 3: Criar script** — migrar plotagem de `plot-comparativo-media-primeiro.py::main` usando `calcular_series`, `cfg.rotulo`, `cfg.sufixo`, `destino`; saída `comparativo-media-primeiro-{cfg.sufixo}.png`.

- [ ] **Step 4: Rodar** `python -m unittest tests.test_analises -v` e script em `pedra-molhada`; PASS.
- [ ] **Step 5: Commit** — `git add coffehumi/analises/comparativo_media_primeiro.py scripts/comparativo_media_primeiro.py tests/test_analises.py && git commit -m "feat(comparativo): migra comparativo media vs primeiro valor"`

---

### Task 12: Grão de bico, README e verificação final

**Files:** Create `medidas-grao-bico/`; Modify `README.md`, `.gitignore` (se necessário); Test: parity + smoke tests

- [ ] **Step 1: Criar pasta de dados** — `mkdir -p medidas-grao-bico` (CSVs novos entram aqui; se ainda não houver dados, pular smoke real e manter teste de config).

- [ ] **Step 2: Atualizar README** — renomear referências `medidas-secas`/`medidas-molhadas` → `medidas-pedras-secas`/`medidas-pedras-molhadas`; documentar `--dataset pedra-seca|pedra-molhada|grao-bico`, `--saida resultados/<dataset>`, `--par A B`, e árvore nova.

- [ ] **Step 3: Verificação de paridade do DTW entre pesos (pedra molhada)**

```bash
rm -rf /tmp/coffehumi-paridade
python scripts/dtw_comparacoes.py --dataset pedra-molhada --saida /tmp/coffehumi-paridade
python - <<'PY'
import pandas as pd
velho = pd.read_csv("medidas-pedras-molhadas/dtw-entre-pesos-molhada.csv")
novo = pd.read_csv("/tmp/coffehumi-paridade/dtw-entre-pesos-pedra-molhada.csv")
ordem = ["peso_a", "peso_b"]
velho = velho.sort_values(ordem).reset_index(drop=True)
novo = novo.sort_values(ordem).reset_index(drop=True)
pd.testing.assert_frame_equal(velho, novo, check_exact=False, atol=1e-5, rtol=1e-5)
print("Paridade OK")
PY
```

Expected: `Paridade OK`.

- [ ] **Step 4: Rodar suíte completa**

```bash
python -m unittest discover -s tests -v
python -m unittest medidas-pedras-molhadas/test_comum.py -v
```

Expected: PASS.

- [ ] **Step 5: Smoke de todos os scripts (pedra-molhada)**

```bash
rm -rf /tmp/coffehumi-final
for s in series_temporais diferencas comparativo_media_primeiro similaridade_inicial \
         dtw_comparacoes dtw_series dtw_janelas pearson_janelas pico_inicial \
         sincronizacao_pico similaridade_segmentos; do
  python "scripts/${s}.py" --dataset pedra-molhada --saida /tmp/coffehumi-final || exit 1
done
python scripts/pearson_janelas_estatisticas.py --dataset pedra-molhada --saida /tmp/coffehumi-final
```

Expected: todos saem com código 0 e geram arquivos em `/tmp/coffehumi-final`.

- [ ] **Step 6: Smoke do grão de bico (quando houver CSVs)** — `python scripts/series_temporais.py --dataset grao-bico --saida /tmp/coffehumi-grao-bico`; expected saída sem erros e arquivo `...grao-bico.png`.

- [ ] **Step 7: Commit** — `git add -A && git commit -m "docs: atualiza README e adiciona dataset grao-bico"`

---

## Auto-revisão do plano

- **Cobertura da spec:** rename das pastas, `DatasetConfig`/registro, núcleo `dados`/`series`/`dtw`/`graficos`, par padrão com prioridade `--par` > `par_padrao` > maior peso repetido, compatibilidade do legado, todas as análises migradas para módulos + scripts com `--dataset`/`--saida`, saídas em `resultados/`, testes e paridade — todos têm task correspondente.
- **Sem placeholders:** códigos dos módulos e testes estão explicitados; nas plotagens, cada task aponta o arquivo/função exatos a migrar e as substituições obrigatórias (globais → `cfg`/`destino`).
- **Consistência de tipos/nomes:** `DatasetConfig` inclui `pares_diferenca` (necessário para manter a regra da pedra seca fora do código de análise); todas as tasks usam `selecionar_par`, `medias_janela_comum`, `distancia_dtw`, `dtw_numpy`, `distancia_para_similaridade`, `salvar_csv`, `salvar_figura`, `plotar_heatmap`.
