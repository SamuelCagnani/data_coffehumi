# data_coffehumi — Documento de Preparação para Reunião

**Tema:** Data fusion para estimar a taxa de secagem do café a partir de grandezas
elétricas do motor (corrente → torque → carga → massa → umidade).

**Objetivo deste documento:** registrar o contexto do projeto, o estado atual do
repositório, a análise do manual do inversor WEG CFW500 e os pontos que devem ser
levados e decididos na reunião.

---

## Resumo executivo

- O projeto quer estimar **umidade/taxa de secagem do café em tempo real** usando
  apenas as grandezas elétricas do motor que aciona o secador, com o **torque como
  proxy da carga/massa** do tambor.
- Até agora foram feitos ensaios com **pedra seca e molhada em pesos fixos**
  (0–380 kg) e análises de **séries temporais, diferenças entre pesos e DTW**. A
  corrente mostrou-se repetível e discriminativa entre cargas, mas ainda não há
  torque nem perda de massa nos dados.
- O inversor é um **WEG CFW500**. A análise do manual mostra que ele **já calcula
  torque (P0009)**, mas **somente no modo vetorial V V W**; em V/f (padrão de
  fábrica) o torque não está disponível. Antes de investir em fórmulas, é preciso
  confirmar o modo de controle, parametrizar o motor e validar o torque.
- A lacuna principal é experimental: os ensaios atuais têm **massa constante**. Para
  correlacionar torque com **diminuição de massa**, é necessário um ensaio de
  secagem real com pesagem/umidade periódica como ground truth.

---

## 1. Objetivo do projeto

Construir um **soft sensor** capaz de estimar a umidade do café durante a secagem
mecânica a partir de medições do motor, usando técnicas de data fusion.

Cadeia física assumida:

```
umidade do grão ↓
        → massa do lote ↓
        → atrito e carga inercial ↓
        → torque exigido do motor ↓
        → corrente do estator e potência ativa ↓
```

Pergunta central: **é possível estimar a umidade do café em tempo real e de forma
não invasiva usando apenas as grandezas elétricas do motor?**

Referências conceituais citadas na documentação do projeto (pasta pai):
`preparacao-reuniao-data-fusion.md` e `roteiro-apresentacao-data-fusion.md`, com o
artigo-base Alves et al. (2013), modelos de cinética de secagem (Midilli,
Henderson & Pabis modificado) e técnicas de estimação de torque (EKF, MRAS, SMO).

---

## 2. Estado atual do repositório

| Item | Situação |
|---|---|
| Branch local | `master`, **1 commit atrás de `origin/master`** |
| Último commit remoto | `db1fc00` — "dtw" (2026-10-23) |
| Commit local anterior | `64e9418` — "issue 1" |
| Manual do inversor | PDF **não versionado** no repositório |
| Alterações não commitadas | PNGs modificados e scripts/figuras novos em `medidas-pedras-molhadas/` e `medidas-pedras-secas/` |

**Ação recomendada antes da reunião:** `git pull` para trazer o commit `dtw`
(contém `dtw-comparacoes.py`, CSVs e figuras de DTW para seca e molhada).

### Histórico resumido

1. **`issue 1`** — campanhas de medição com pedra seca/molhada e primeiros scripts
   de séries temporais e diferenças entre pesos.
2. **Trabalho local** — `plot-comparativo-media-primeiro.py` e `plot-dtw-series.py`
   (comparação média × primeiro ponto do segundo e DTW das séries).
3. **`dtw`** — `dtw-comparacoes.py`: repetibilidade entre ensaios do mesmo peso,
   comparação DTW entre pesos e visualização do caminho de alinhamento.

---

## 3. Base de dados atual

### 3.1 Ensaios de corrente (pedra seca e molhada)

Formato dos CSVs:

```
Tempo,Corrente
15:55:49.963,0.0
15:55:50.037,0.9
...
```

- Amostragem de aproximadamente **13 Hz** (passo ~0,073 s).
- Tempo no formato `HH:MM:SS.mmm`; os scripts convertem para tempo decorrido em
  segundos a partir da primeira amostra.
- **Apenas a corrente é registrada.** Não há tensão, frequência, RPM nem torque.

| Pasta | Condição | Pesos |
|---|---|---|
| `medidas-pedras-secas/` | Pedra seca | 0, 100, 200 kg (2–5 repetições) |
| `medidas-pedras-molhadas/` | Pedra molhada | 220, 240, 260, 280, 320, 340, 360, 380 kg (2 repetições) |

### 3.2 Dados anteriores do inversor (pasta pai `DadosInversor/`)

- `tambor_vazio/`, `tambor_100kg/`, `tambor_200kg/`: CSVs `data,hora,corrente`.
- `processados/`: séries agregadas por segundo (`segundo,corrente_media,corrente_primeiro`).
- `processamento_corrente.ipynb`: notebook de pré-processamento (média por segundo,
  primeiro valor do segundo, média móvel).
- `figuras/`: gráficos comparativos entre vazio, 100 kg e 200 kg.

---

## 4. O que já foi analisado

### 4.1 Séries temporais médias por peso
Script: `scripts/series_temporais.py` (e equivalente em secas).

- Alinha os ensaios em `t = 0`, interpola numa grade comum e calcula a média ponto
  a ponto por peso.
- Saída: `series-temporais-media-molhadas.png` / `series-temporais-media-secas.png`.

### 4.2 Diferenças ponto a ponto entre pesos
Script: `scripts/diferencas.py`.

- Pasta seca: `100−vazio`, `200−vazio`, `200−100`.
- Pasta molhada: diferenças entre pesos consecutivos.
- Saída: `diferencas-series-molhada.png` / `diferencas-series-seca.png`.

### 4.3 DTW (Dynamic Time Warping)
Script: `dtw-comparacoes.py` (commit `dtw`).

- Compara a **forma** das curvas permitindo deslocamentos no tempo.
- Calcula:
  - **repetibilidade** entre ensaios do mesmo peso;
  - **distância DTW e euclidiana entre pesos** e a razão entre elas;
  - matriz de custo e caminho de alinhamento.
- Saídas: `dtw-repetibilidade-*.csv`, `dtw-entre-pesos-*.csv`, `dtw-matriz-*.png`,
  `dtw-alinhamento-*.png`.

**Conclusão parcial:** a corrente é repetível e discrimina os pesos, o que valida
seu uso como proxy. Porém, todos os dados têm **massa constante** — não há curva de
perda de massa.

---

## 5. Análise do manual do inversor — WEG CFW500

**Arquivo:** `WEG-cfw500-manual-de-programacao-10001469555-1.8x-manual-portugues-br.pdf`
(manual de programação, versão 1.8X, 2014, 174 páginas).

> Observação: é o manual de programação, não o manual de instalação/usuário. A
> versão do firmware do equipamento em campo pode diferir; confirmar os parâmetros
> disponíveis na unidade real.

### 5.1 Modos de controle

| Modo | Parâmetro | Característica |
|---|---|---|
| **V/f (escalar)** | `P0202 = 0` | Padrão de fábrica. Suitable para bombas/ventiladores. Não fornece torque. |
| **V V W (vetorial)** | `P0202 = 5` | Estima torque e escorregamento medindo apenas a corrente de saída. Necessita dados de placa e autoajuste. |

### 5.2 Grandezas disponíveis (parâmetros de leitura)

| Parâm. | Descrição | Unidade / faixa | Página |
|---|---|---|---|
| P0002 | Velocidade de saída (motor) | rpm na escala de P0001 | 16-1 |
| P0003 | Corrente do motor | A RMS (0–200 A) | 16-1 |
| P0004 | Tensão do barramento CC | V (0–2000) | 16-1 |
| P0005 | Frequência de saída real | Hz | 16-2 |
| P0007 | Tensão de saída (linha) | V | 16-3 |
| **P0009** | **Torque no motor** | **% do torque nominal (−1000 a +1000%)** | **16-3** |
| P0010 | Potência de saída | kW | 16-3 |
| P0011 | Fator de potência | −1,00 a 1,00 | 16-3 |
| P0030 | Temperatura do módulo de potência | °C | 16-5 |
| P0037 | Sobrecarga do motor (Ixt) | % | 15-2 |

**Importante:** o P0009 tem propriedade `ro, V V W`, ou seja, **só está disponível
no modo vetorial V V W**. Em V/f não há torque.

### 5.3 Como o inversor obtém o torque

- No modo **V V W**, o inversor estima o torque e o escorregamento **medindo apenas
  a corrente de saída** e aplicando um modelo do motor.
- Entradas do modelo (dados de placa): `P0399` rendimento, `P0400` tensão,
  `P0401` corrente, `P0402` rotação, `P0403` frequência, `P0404` potência,
  `P0407` fator de potência e `P0409` resistência estatórica.
- A resistência estatórica é obtida pela rotina de **autoajuste** (`P0408 = 1`),
  que injeta corrente CC com o motor parado e grava o valor em `P0409`.
- Parametrização incorreta implica estimativa de torque enviesada.

### 5.4 Fórmulas

**Potência de saída (explícita no manual, p. 16-3):**

```
P0010 = 1,732 × P0003 × P0007 × P0011
```

onde `1,732 = √3`, `P0003` é a corrente RMS medida, `P0007` é a tensão de linha de
saída e `P0011` é o fator de potência.

**Torque em N·m (derivada a partir do P0009):**

```
T_nom  = 9550 × P0404[kW] / P0402[rpm]
T[N·m] = (P0009 / 100) × T_nom
```

`P0404` é um código de potência (0 = 0,12 kW … 19 = 22 kW), não o valor em kW
diretamente — usar a tabela do manual (p. 10-7).

**Corrente ativa (proxy direto de torque em fluxo constante):**

```
Ia = P0003 × P0011
```

**Escorregamento (relações gerais de motor de indução):**

```
n_s = 120 × f / p          (rotação síncrona, rpm)
s   = (n_s − n) / n_s      (escorregamento)
```

**Observação:** o manual **não apresenta fórmula fechada de torque** nem informa
sua exatidão; o cálculo é interno ao controle V V W.

### 5.5 Como registrar o torque sem recalcular

- **Saída analógica:** configurar `P0251`/`P0254` (função da AO1/AO2) com
  `11 = Torque Motor`, fundo de escala **200%**. Ajustar ganho (`P0252`/`P0255`) e
  sinal (`P0253`/`P0256`: 0–10 V, 0–20 mA, 4–20 mA etc.). Tabela 12.3, p. 12-7.
- **Saída digital:** `P0293 Torque Tx` (limiar de torque, 0–200%) com funções
  `8 = Torque > Tx` e `9 = Torque < Tx`.
- **Comunicação:** a linha CFW500 aceita plug-ins de RS485/Modbus, CAN, Ethernet
  etc. (cap. 17), permitindo ler P0009, P0010, P0011, P0005, P0007 e P0004
  diretamente.

Registrar o torque por comunicação/analógico é mais confiável do que reconstruí-lo
a partir da corrente.

### 5.6 Limitações e cuidados

- O torque é **eletromagnético (entreferro)**, não torque no eixo. Em rotação
  constante, `T_em ≈ T_carga + T_perdas`; as perdas (atrito/ventilação) são um
  offset praticamente fixo → trabalhar com **ΔT relativo a uma linha de base**.
- A estimativa depende dos dados de placa e do autoajuste. Validar contra uma
  medição independente (carga conhecida/dinamômetro) antes de confiar no valor.
- Em frequências muito baixas a estimativa tende a piorar; verificar em que rotação
  o tambor opera.
- O manual não informa a exatidão do torque. Como a perda de umidade deve gerar uma
  variação pequena de carga, é essencial medir o **piso de ruído**.
- `P0002` mostra a velocidade na escala de P0001 e, segundo o manual, não reflete
  as compensações de frequência (para a frequência real usar `P0005`). Confirmar na
  prática qual corresponde à rotação real do tambor.

---

## 6. Implicações para o objetivo do projeto

1. **O inversor já calcula torque** — o caminho mais direto é ler `P0009` (e
   `P0010`, `P0011`) em vez de reconstruir torque apenas da corrente.
2. **Confirmar o modo de controle** (`P0202`). Se os dados foram coletados em V/f,
   não existe torque disponível e será necessário reconfigurar para V V W.
3. **A corrente continua válida como proxy** (torque ∝ corrente ativa em fluxo
   constante), mas o torque corrige variações de tensão e fator de potência.
4. **O torque é do motor, não do tambor.** Para relacionar com a massa, é preciso
   uma calibração estática com cargas conhecidas (as pedras já fornecem isso).
5. **A calibração estática permite** `corrente/torque → massa` e, num ensaio real,
   `massa(t) → dm/dt → umidade` (com a massa seca constante:
   `X(t) = (m(t) − m_seca) / m_seca`).
6. **Cuidado com confundidores:** aquecimento do enrolamento (Rs sobe), tensão da
   rede, nível/inclinação do tambor, atrito e fluidez do café, transiente inicial e
   quantização de 1 casa decimal.

---

## 7. Lacunas e riscos

| Lacuna / risco | Impacto | Como tratar |
|---|---|---|
| Dados atuais só de corrente | Não há torque registrado | Reconfigurar/logar P0009 via Modbus ou AO |
| Massa constante nos ensaios (pedras) | Não há perda de massa para correlacionar | Ensaio de secagem real com pesagem periódica |
| Modo de controle desconhecido | Torque pode nem estar sendo calculado | Verificar `P0202` |
| Dados de placa do motor desconhecidos | Estimativa de torque enviesada | Levantar P0400–P0404, P0407; autoajuste |
| Rotação do tambor desconhecida | Efeito na qualidade do torque | Medir P0005 / relação de transmissão |
| Sem ground truth de umidade | Impossível validar o soft sensor | Método de estufa ou balança + teor de água |
| Piso de ruído desconhecido | Pode inviabilizar detectar pequenas variações | Medir ΔT entre cargas conhecidas |
| Versão do manual × firmware | Parâmetros podem diferir | Confirmar na unidade real |

---

## 8. Pauta da reunião

### 8.1 Status para comunicar

- A última tarefa foi a análise **DTW** das curvas de corrente (repetibilidade e
  diferença entre pesos).
- A corrente é repetível e discriminativa entre cargas, mas ainda trabalhamos
  **apenas com corrente**, sem torque e sem perda de massa.

### 8.2 Achados principais (manual do inversor)

- O CFW500 **já calcula torque (P0009)**, porém **somente no modo V V W**
  (`P0202 = 5`). Em V/f não há torque.
- A estimativa usa o modelo do motor e depende de parametrização e autoajuste.
- Existe fórmula explícita apenas para a potência de saída
  (`P0010 = √3 · V · I · cosφ`); a de torque é interna.
- O torque pode ser registrado direto por saída analógica (opção 11, fundo 200%) ou
  por comunicação.

### 8.3 Decisões necessárias

- [ ] Podemos mudar o inversor para **V V W e rodar o autoajuste**?
- [ ] Como vamos **registrar os parâmetros**: Modbus/fieldbus ou saída analógica?
- [ ] Temos os **dados de placa do motor** (P0400–P0404, P0407)?
- [ ] Quem fornece a **massa/umidade de referência** durante a secagem?
- [ ] Vamos fazer um **ensaio piloto de secagem** nesta fase?
- [ ] Qual a **rotação real** do tambor e existe relação de transmissão?

### 8.4 Perguntas ao grupo

- Os dados atuais foram coletados em V/f ou V V W?
- O autoajuste já foi feito alguma vez? Qual o valor de P0409?
- Há acesso à comunicação do inversor (RS485/CAN/Ethernet)?
- Existe balança/célula de carga disponível para pesar o lote durante a secagem?
- Qual o cronograma para um ensaio de secagem real?

### 8.5 Próximos passos propostos

1. `git pull` para trazer o commit `dtw`.
2. Levantar `P0202`, modelo do inversor (`P0029`/`P0295`/`P0296`) e dados do motor.
3. Configurar V V W + autoajuste e validar o `P0009`.
4. Passar a registrar `P0009`, `P0010`, `P0011`, `P0005`, `P0007` e `P0004`.
5. Calibrar ΔT com as pedras e medir o **piso de ruído**.
6. Planejar o ensaio de secagem com massa decrescente e ground truth.

### 8.6 Frase para abrir o tema

> "Descobrimos que o inversor já calcula o torque, mas só no modo vetorial; antes de
> investir em fórmulas, precisamos confirmar o modo de controle e calibrar o torque
> com os dados que já temos."

---

## 9. Plano de ação da semana

| # | Ação | Responsável | Saída esperada |
|---|---|---|---|
| 1 | Puxar commit `dtw` e revisar resultados | — | Repositório atualizado |
| 2 | Levantar modelo do inversor e modo de controle | — | `P0202`, `P0029`, `P0295` |
| 3 | Levantar dados de placa do motor | — | P0400–P0404, P0407 |
| 4 | Configurar V V W + autoajuste | — | P0009 disponível e validado |
| 5 | Definir canal de aquisição do torque | — | Modbus ou AO |
| 6 | Calibrar ΔT com pedras e estimar ruído | — | Curva ΔT × carga |
| 7 | Especificar ensaio de secagem real | — | Protocolo + ground truth |

---

## 10. Mapa de arquivos

```
data_coffehumi/
├── README.md                         (este documento)
├── requirements.txt                  (numpy, pandas, matplotlib, tslearn)
├── WEG-cfw500-manual-de-programacao-*.pdf
│
├── coffehumi/                        (núcleo reutilizável)
│   ├── config.py                     (datasets, CLI, pastas de saída)
│   ├── dados.py                      (leitura dos CSVs)
│   ├── series.py                     (séries médias, janelas, distâncias)
│   ├── dtw.py                        (DTW)
│   ├── graficos.py                   (figuras e CSVs)
│   └── analises/                     (análises migradas)
│
├── scripts/                          (CLI por análise)
│   ├── series_temporais.py
│   ├── diferencas.py
│   ├── comparativo_media_primeiro.py
│   ├── similaridade_inicial.py
│   ├── dtw_comparacoes.py
│   ├── dtw_series.py
│   ├── dtw_janelas.py
│   ├── pearson_janelas.py
│   ├── pearson_janelas_estatisticas.py
│   ├── pico_inicial.py
│   ├── sincronizacao_pico.py
│   └── similaridade_segmentos.py
│
├── medidas-pedras-secas/             (0, 100, 200 kg *.csv + legado)
├── medidas-pedras-molhadas/          (220–380 kg *.csv + legado)
├── medidas-grao-bico/                (dados novos de grão de bico)
├── resultados/<dataset>/             (saídas padrão dos scripts)
├── tests/                            (testes das análises)
└── docs/                             (plano e documentação)
```

Os dados são organizados por dataset (`pedra-seca`, `pedra-molhada`,
`grao-bico`), configurados em `coffehumi/config.py`. Cada pasta de medidas guarda
os `.csv` de corrente × tempo do seu experimento; `medidas-grao-bico/` está vazia
até a chegada dos primeiros ensaios.

---

## 11. Ambiente e reprodutibilidade

- Python 3 com `numpy`, `pandas`, `matplotlib` e `tslearn`.
- Dependências fixadas em `requirements.txt`.
- Os scripts usam backend `matplotlib` "Agg" (não abrem janela; apenas salvam PNG).
- Os scripts CLI ficam em `scripts/` e recebem `--dataset`, `--saida` (padrão
  `resultados/<dataset>`) e, nas análises de par único, `--par A B`:

```bash
pip install -r requirements.txt
python scripts/series_temporais.py --dataset pedra-molhada
python scripts/diferencas.py --dataset pedra-seca
python scripts/dtw_comparacoes.py --dataset pedra-molhada --saida resultados/pedra-molhada
python scripts/dtw_series.py --dataset pedra-molhada
python scripts/dtw_janelas.py --dataset pedra-molhada --par 360kgPedraMolhada.csv "360kgPedraMolhada(2).csv"
```

- Datasets disponíveis: `pedra-seca`, `pedra-molhada` e `grao-bico`. As saídas
  vão para `resultados/<dataset>/` por padrão, ou para o diretório indicado em
  `--saida`.

---

## 12. Glossário

| Termo | Significado |
|---|---|
| **Inversor / VFD** | Equipamento que controla a frequência e a tensão do motor. |
| **V/f** | Controle escalar que mantém a relação tensão/frequência. |
| **V V W** | Controle vetorial da WEG, que estima torque e escorregamento. |
| **P0009** | Torque do motor em % do torque nominal (só em V V W). |
| **Torque eletromagnético** | Torque gerado no entreferro; difere do torque no eixo pelas perdas. |
| **Escorregamento (s)** | Diferença relativa entre rotação síncrona e rotação real. |
| **DTW** | Dynamic Time Warping; compara formas de séries com deslocamento no tempo. |
| **Soft sensor** | Estimativa de uma variável difícil de medir a partir de outras medições. |
| **Ground truth** | Medida de referência (ex.: umidade por estufa, massa por balança). |
| **Data fusion** | Fusão de múltiplas fontes de dados para estimar uma variável. |

---

## 13. Referências

- WEG. **CFW500 — Manual de Programação** (v1.8X, 2014), arquivo local
  `WEG-cfw500-manual-de-programacao-10001469555-1.8x-manual-portugues-br.pdf`.
- Documentação do projeto na pasta pai:
  - `preparacao-reuniao-data-fusion.md`
  - `roteiro-apresentacao-data-fusion.md`
  - `Documentação IF (1)/Documentação do Sistema de Secagem CampoTech.docx`
- Alves, G. E. et al. (2013). *Coffee Science*, v. 8, n. 2, p. 238–247
  (artigo-base de cinética de secagem citado no roteiro).
- Literatura de cinética de secagem e estimação de torque listada em
  `preparacao-reuniao-data-fusion.md`.
