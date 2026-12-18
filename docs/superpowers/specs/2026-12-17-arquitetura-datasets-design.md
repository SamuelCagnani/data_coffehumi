# Arquitetura de datasets e núcleo de análises compartilhado

**Data:** 2026-12-17
**Status:** aprovado para planejamento

## Objetivo

Permitir que os mesmos scripts de análise (séries temporais médias, diferenças
entre pesos, DTW, correlação de Pearson em janelas deslizantes, pico inicial,
sincronização, similaridade de segmentos etc.) sejam executados em diferentes
conjuntos de medições — pedra seca, pedra molhada e grão de bico — sem duplicar
código e sem hardcode de material, condição, pasta ou par de arquivos.

## Fora de escopo

- Alterar o formato dos CSVs brutos.
- Recalcular ou mover as saídas já existentes das pedras.
- Criar CLI instalável com `pyproject.toml` (alternativa descartada por ora).

## Nomenclatura dos datasets

Os diretórios de dados brutos passam a deixar explícito o material:

| Dataset        | Pasta de dados              | Material      | Condição |
|----------------|-----------------------------|---------------|----------|
| `pedra-seca`   | `medidas-pedras-secas/`     | Pedra         | Seca     |
| `pedra-molhada`| `medidas-pedras-molhadas/`  | Pedra         | Molhada  |
| `grao-bico`    | `medidas-grao-bico/`        | Grão de Bico  | única    |

As pastas atuais `medidas-secas/` e `medidas-molhadas/` são renomeadas via
`git mv`, preservando o histórico e as saídas antigas.

## Estrutura proposta

```
data_coffehumi/
├── medidas-pedras-secas/          # bruto + saídas antigas, sem mudança de conteúdo
├── medidas-pedras-molhadas/       # bruto + saídas antigas, sem mudança de conteúdo
├── medidas-grao-bico/             # novos CSVs brutos
├── coffehumi/                     # núcleo reutilizável
│   ├── __init__.py
│   ├── dados.py                   # Ensaio, listar_arquivos, carregar_ensaio(s), extrair_peso
│   ├── series.py                  # grade, interpolação, normalização, Pearson
│   ├── dtw.py                     # distância/similaridade DTW, alinhamento, janelas
│   ├── graficos.py                # backend Agg, DPI, helpers de figura
│   ├── config.py                  # DatasetConfig e registro de datasets
│   └── analises/                  # funções puras de análise
│       ├── series_temporais.py
│       ├── diferencas.py
│       ├── dtw_comparacoes.py
│       ├── dtw_janelas.py
│       ├── pearson_janelas.py
│       ├── pico_inicial.py
│       ├── sincronizacao.py
│       ├── similaridade_segmentos.py
│       └── inicializacao.py
├── scripts/                       # entrypoints finos por análise
├── resultados/                    # novas saídas, por dataset
│   ├── pedra-seca/
│   ├── pedra-molhada/
│   └── grao-bico/
├── tests/                         # testes do núcleo e das análises
└── README.md
```

## Componentes e interfaces

### `coffehumi/config.py`

```python
@dataclass(frozen=True)
class DatasetConfig:
    id: str                  # "grao-bico"
    pasta: Path              # "medidas-grao-bico"
    material: str            # "Grão de Bico"
    condicao: str | None     # "Seca", "Molhada" ou None
    sufixo: str              # "grao-bico", "pedra-seca", "pedra-molhada"
    rotulo: str              # "Grão de Bico", "Pedra Seca", "Pedra Molhada"
    par_padrao: tuple[str, str] | None = None
```

O registro `DATASETS` contém as três entradas. `sufixo_figura` e
`nome_amigavel`, hoje baseados em substring do nome da pasta, deixam de existir;
os analysis functions recebem `DatasetConfig`.

### `coffehumi/dados.py`

Migra `comum.py` mantendo o contrato de `Ensaio` e as funções de leitura.
`listar_arquivos(pasta)` continua filtrando CSVs cujo nome contém `<número>kg`,
evitando confundir CSVs de resultado com ensaios.

### `coffehumi/series.py` e `coffehumi/dtw.py`

Recebem as funções matemáticas hoje em `comum.py` e nos scripts de DTW/Pearson,
sem dependência de matplotlib ou de caminhos de arquivo.

### `coffehumi/analises/*`

Cada módulo expõe funções puras que recebem `list[Ensaio]` (ou pares de ensaios)
e parâmetros (janela, passo, par de referência) e retornam tabelas/arrays.
Nenhuma função grava arquivos nem usa `__file__` para localizar dados.

### `scripts/*`

Cada script:

- aceita `--dataset` (ou `--entrada`/`--saida`), `--par A B` quando aplicável e
  `--saida` default `resultados/<dataset.id>/`;
- resolve o `DatasetConfig` e carrega os ensaios via `coffehumi.dados`;
- chama a função de análise e delega a escrita de CSV/PNG/HTML aos helpers de
  saída;
- não contém regras de negócio.

### Par de referência

Análises de um único par (janelas Pearson, janelas DTW, pico inicial) não podem
depender de nomes fixos como `360kgPedraMolhada.csv`. Prioridade:

1. `--par A.csv B.csv` explícito;
2. `par_padrao` definido no `DatasetConfig`, se existir;
3. seleção automática: maior peso com pelo menos duas repetições, usando a
   primeira e a segunda ocorrência;
4. erro claro se não houver par válido.

Para o grão de bico (uma condição), o item 3 atende por padrão.

## Fluxo de dados

1. `--dataset grao-bico` resolve `DatasetConfig` para `medidas-grao-bico/`.
2. `carregar_ensaios` lê os CSVs brutos e devolve `list[Ensaio]`.
3. A análise roda sobre os ensaios em memória.
4. Resultados são salvos em `resultados/grao-bico/` (CSV, PNG, HTML, PDF),
   sem tocar nos dados brutos nem nas saídas antigas.

## Compatibilidade e migração

1. Renomear `medidas-secas/` → `medidas-pedras-secas/` e `medidas-molhadas/`
   → `medidas-pedras-molhadas/` com `git mv`.
2. Criar o pacote `coffehumi/` migrando `comum.py` (`medidas-molhadas/comum.py`)
   e as funções dos scripts de análise.
3. Enquanto durar a migração, manter `medidas-pedras-molhadas/comum.py` como
   reexport de `coffehumi` se necessário para os scripts antigos.
4. Migrar as análises uma a uma para `coffehumi/analises/` + `scripts/`,
   validando paridade de saída com a versão antiga para `pedra-molhada`.
5. Atualizar `README.md` (seção de mapa de arquivos e comandos) e o
   `.gitignore` para as novas saídas, se aplicável.
6. Adicionar `medidas-grao-bico/` com os CSVs brutos e configurar a entrada
   `grao-bico`.

Scripts antigos dentro das pastas de pedra podem permanecer como legado, sem
necessidade de apagá-los nesta mudança.

## Erros e casos de borda

- Pasta de dataset inexistente ou sem CSVs válidos: mensagem clara e saída
  diferente de zero.
- Nome de arquivo sem `<número>kg`: ignorado em `listar_arquivos`, erro
  explícito em `carregar_ensaio`.
- Seleção automática de par sem duas repetições: erro indicando passar `--par`.
- Análises que exigem duração mínima (janelas) mantêm validação de duração.

## Testes

- Migrar `medidas-molhadas/test_comum.py` para `tests/test_dados.py`,
  `tests/test_series.py` e `tests/test_dtw.py`.
- Migrar `test_dtw_pico_inicial.py` e
  `test_janela_deslizante_pearson.py` para `tests/` testando as funções puras.
- Testar `DatasetConfig`/registro e resolução de par padrão (incluindo seleção
  automática e erro).
- Teste de reprodutibilidade: rodar uma análise (ex.: DTW entre pesos) via
  função nova com `pedra-molhada` e comparar tabela gerada com a saída antiga.

## Critérios de aceite

- `python -m unittest discover -s tests` passa.
- Os scripts novos rodam para `pedra-seca`, `pedra-molhada` e `grao-bico`
  apenas trocando `--dataset`.
- Nenhum nome de material, condição ou par de arquivos está hardcoded no código
  de análise.
- Saídas novas vão para `resultados/<dataset>/`; arquivos brutos e saídas
  antigas das pedras permanecem intactos (apenas caminho das pastas renomeado).
