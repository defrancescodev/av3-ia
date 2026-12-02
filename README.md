# av3-ia

Trabalho AV3 de Inteligência Artificial (UNIFOR): busca e otimização meta-heurística.
Escopo: Parte 1 (busca contínua), 2.1 (8 rainhas), 2.2 (caixeiro-viajante 3D), 2.3 (comparação em 50 dimensões) e relatório ([`relatorio/relatorio.pdf`](relatorio/relatorio.pdf)).

Python 3.12 ou superior. As Partes 1, 2.1 e 2.2 usam a biblioteca padrão; a Parte 2.3 e os gráficos usam NumPy e Matplotlib. Nenhuma biblioteca de algoritmos de otimização é utilizada.

```powershell
pip install -r requirements.txt
python main.py              # testes, experimentos completos, figuras e tabelas
python main.py --rapido     # versão curta para conferir que tudo executa
python main.py --verificar  # testes e conferência dos resultados salvos
python main.py --graficos   # somente figuras e tabelas
```

## Estrutura

- **Parte 1 — Busca contínua:**
  - `problemas.py`: seis funções, caixas, sentidos de otimização e referências.
  - `algorithms/base.py`: resultado, limites de execução e contadores compartilhados.
  - `algorithms/hill_climbing.py`: classe `HillClimbing`.
  - `algorithms/busca_local_aleatoria.py`: classe `LocalRandomSearch` (LRS).
  - `algorithms/busca_global_aleatoria.py`: classe `GlobalRandomSearch` (GRS).
  - `experimento.py`: modos rápido/completo, modas, parâmetros e verificação.
  - `referencias.py`: auditoria numérica independente das referências aproximadas.
  - `tests/test_buscas.py`: testes das funções, restrições, métodos e reprodução.
- **Parte 2.1 — Problema das 8 rainhas:**
  - `rainhas.py`: representação do tabuleiro, pares atacantes $h(x)$ e aptidão $f(x) = 28 - h(x)$.
  - `algorithms/tempera_simulada.py`: classe `SimulatedAnnealing` (alias `TemperaSimulada`).
  - `experimento_rainhas.py`: coleta das 92 soluções distintas, custo computacional e `--verificar`.
  - `tests/test_rainhas.py`: testes do tabuleiro, perturbação, parada no ótimo e coleta das 92 soluções.
- **Parte 2.2 — Caixeiro-viajante 3D (drone):**
  - `CaixeiroGruposGA.csv`: base de 161 pontos (origem na região 0 + 4 regiões com 40 pontos cada).
  - `caixeiro.py`: leitura do CSV, seleção de $N_{\text{pontos}}$ por região e cálculo de distância 3D com retorno à origem.
  - `algorithms/algoritmo_genetico_caixeiro.py`: classe `TSPGeneticAlgorithm` (alias `AlgoritmoGeneticoCaixeiro`).
  - `experimento_caixeiro.py`: modos rápido/completo, moda de gerações e comparação de elitismo ($N_e$).
  - `tests/test_caixeiro.py`: testes de leitura do CSV, custo exato, crossover OX1, mutação swap e critérios de parada.
- **Parte 2.3 — Comparação em 50 dimensões:**
  - `problema_50d.py`: função objetivo, domínio e interpretação adotada.
  - `algorithms/algoritmo_genetico_continuo.py`: classe `AlgoritmoGeneticoContinuo` (torneio, SBX, mutação gaussiana, elitismo).
  - `algorithms/tempera_simulada_continua.py`: classe `TemperaSimuladaContinua`.
  - `experimento_comparacao.py`: tamanhos de população, comparação e convergência.
  - `tests/test_comparacao.py`: testes da função, dos operadores e das buscas.
- **Execução e relatório:**
  - `main.py`: ponto de entrada único.
  - `graficos.py` e `tabelas.py`: figuras e tabelas geradas a partir de `resultados/`.
  - `relatorio/relatorio.pdf`: relatório no formato IEEE.
- **Saídas:**
  - `resultados/`: CSVs e metadados das execuções (`rapido/`, `completo/`, `rainhas/`, `caixeiro/` e `comparacao/`).

---

## Parte 1 — Busca contínua (Issues #01 a #07)

### Fórmulas conferidas no PDF

Foram renderizadas e inspecionadas visualmente as páginas 1 a 5 do PDF do enunciado. Nas expressões abaixo, `x=x1`, `y=x2`, `exp(z)=e^z`, e os ângulos são em radianos.

| ID | Função implementada | Caixa | Sentido |
|---|---|---|---|
| f1 | `x² + y²` | `[-100,100]²` | mínimo |
| f2 | `exp(-(x²+y²)) + 2*exp(-((x-1.7)²+(y-1.7)²))` | `[-2,4] × [-2,5]` | máximo |
| f3 | `-20*exp(-0.2*sqrt(0.5*(x²+y²))) - exp(0.5*(cos(2*pi*x)+cos(2*pi*y))) + 20 + e` | `[-8,8]²` | mínimo |
| f4 | `(x²-10*cos(2*pi*x)+10) + (y²-10*cos(2*pi*y)+10)` | `[-5.12,5.12]²` | mínimo |
| f5 | `x*cos(x)/20 + 2*exp(-x²-(y-1)²) + 0.01*x*y` | `[-10,10]²` | máximo |
| f6 | `x*sin(4*pi*x) - y*sin(4*pi*y+pi) + 1` | `[-1,3]²` | máximo |

**Interpretação da função 2 (p. 3):** adotou-se `-((x-1.7)²+(y-1.7)²)`, confirmada posteriormente no slide 24/108 do material de aula (duas gaussianas com picos próximos de `(0,0)` e `(1.7,1.7)`).

**Função 3 (p. 3):** a raiz abrange `0.5*(x²+y²)`; o segundo exponencial contém `0.5*(cos(2*pi*x)+cos(2*pi*y))`; o último termo é `e¹`.
**Função 5 (p. 4):** apenas `x*cos(x)` é dividido por 20; o expoente da gaussiana é `-x²-(y-1)²`, e `0.01*x*y` está fora do exponencial.

### Contrato e decisões dos algoritmos contínuos

Os identificadores Python estão em inglês (`Problem`, `Result`, `LocalRandomSearch`, `GlobalRandomSearch` e `run(problem, *, seed=None)`), enquanto nomes de arquivos, mensagens, opções da CLI e colunas dos CSVs permanecem em português.

```python
from algorithms import HillClimbing, LocalRandomSearch, GlobalRandomSearch
from problemas import PROBLEMS

algorithm = HillClimbing(epsilon=0.1, max_iterations=1000, patience=100)
result = algorithm.run(PROBLEMS[0], seed=42)
print(result.best_point, result.objective_value,
      result.iterations, result.evaluations, result.stop_reason)
```

- **HC:** começa no limite inferior de cada variável. A cada iteração sorteia 16 vizinhos uniformes com `|x_best - y| <= epsilon` em cada coordenada e avança para o melhor deles apenas com melhora estrita.
- **LRS:** começa uniforme na caixa; perturbação gaussiana $\mathcal{N}(\text{melhor}_{x_j}, \sigma^2)$ com $0 < \sigma < 1$. Rejeita candidatos fora da caixa sem avaliar.
- **GRS:** amostragem uniforme independente na caixa a cada iteração. Não recebe `sigma` por inconsistência com o sorteio uniforme (documentado na issue #04).
- **Parada:** teto de `1000` iterações e parada antecipada `patience=100` (motivos `sem_melhora` ou `max_iteracoes`).

### Referências e resultados da Parte 1

| Função | Ponto de referência | Valor de referência | Natureza |
|---|---|---|---|
| f1 | `(0,0)` | `0` | exato |
| f2 | `(1.6973307049,1.6973307014)` | `2.003116746063169` | aproximado |
| f3 | `(0,0)` | `0` | exato |
| f4 | `(0,0)` | `0` | exato |
| f5 | `(0.0149992466,1.0000375032)` | `2.000449969062044` | aproximado |
| f6 | `(2.6274094605,2.6274094605)` | `6.25241038062895` | aproximado |

Critério de sucesso: `abs(objective_value - otimo_referencia) <= 0.01`, com aprovação da configuração quando pelo menos `90/100` rodadas atingem a tolerância.

Sucessos no experimento principal (`1.800` rodadas, `resultados/completo/modas.csv`):

| Função | HC ($\varepsilon=0.1$) | LRS ($\sigma=0.5$) | GRS |
|---|---:|---:|---:|
| f1 | 0/100 | 91/100 | 0/100 |
| f2 | 0/100 | 52/100 | 5/100 |
| f3 | 0/100 | 0/100 | 0/100 |
| f4 | 0/100 | 0/100 | 0/100 |
| f5 | 0/100 | 7/100 | 0/100 |
| f6 | 0/100 | 0/100 | 0/100 |

Varredura de parâmetros (`6.600` rodadas, `resultados/completo/parametros_menores.csv`): os menores valores testados com pelo menos 90 sucessos são **f1/HC $\varepsilon=0.2$** e **f1/LRS $\sigma=0.5$**. O mesmo arquivo registra o menor valor que encontra o ótimo ao menos uma vez.

A moda é calculada sobre os valores arredondados para 2 casas (mesma ordem da tolerância).

---

## Parte 2.1 — Problema das 8 Rainhas com Têmpera Simulada (Issues #08 e #09)

### Modelagem e algoritmo

- **Representação:** tupla de 8 inteiros em `{1..8}` (uma rainha por coluna, conforme Figura 1 do PDF).
- **Avaliação:** $f(x) = 28 - h(x)$, onde $h(x)$ é o número de pares atacantes na mesma linha ou diagonal. Problema de **maximização** com ótimo global em $f(x) = 28$ ($h(x) = 0$).
- **Perturbação local controlada:** sorteia uma única coluna e altera a linha daquela rainha para outra posição distinta em `{1..8}` (vizinhança local de 56 estados dentre os $8^8 = 16.777.216$ arranjos).
- **Resfriamento e aceitação:** decaimento geométrico $T_{k+1} = \alpha T_k$ (slide 48/108) e aceitação de Metropolis para maximização ($P = e^{\Delta / T}$ quando $\Delta \le 0$).
- **Parada:** ao encontrar tabuleiro sem ataques (`otimo_encontrado`) ou atingir `max_iterations` (`max_iteracoes`).

### Coleta das 92 soluções distintas e custo computacional

Executado com `semente_base=20261206`, `temperatura_inicial=5.0`, `taxa_resfriamento=0.99` e `max_iteracoes=2000`. Duplicatas exatas são eliminadas mantendo rotações e reflexões que gerem configurações distintas.

| Métrica | Resultado (`resultados/rainhas/resumo.json`) |
|---|---:|
| Soluções distintas encontradas | 92 (100% livres de ataques) |
| Execuções totais | 527 |
| Execuções com sucesso | 488 (92,60%) |
| Soluções duplicadas descartadas | 396 |
| Execuções sem solução no limite | 39 |
| Iterações acumuladas | 424.254 (média de 805,04/execução) |
| Avaliações acumuladas | 424.781 |
| Tempo total | 3,54 s |

Arquivos gerados: `resultados/rainhas/solucoes_92.csv` e `resultados/rainhas/resumo.json`.

---

## Parte 2.2 — Caixeiro-Viajante 3D com Algoritmo Genético (Issues #10 e #11)

### Base de dados e representação

- **Dataset:** `CaixeiroGruposGA.csv` contém 161 pontos sem cabeçalho (`x, y, z, regiao`):
  - Região `0`: 1 ponto de origem `(0, 0, 0)`.
  - Regiões `1`, `2`, `3` e `4`: 40 pontos cada.
- **Seleção por região:** adotado **$N_{\text{pontos}} = 40$** por região (respeitando $30 < N_{\text{pontos}} < 60$), utilizando todos os **160 pontos de visita + 1 origem**.
- **Cromossomo e custo:** permutação dos 160 índices sem repetição; o custo $\Psi(x)$ soma as distâncias euclidianas 3D partindo da origem, percorrendo toda a permutação e retornando à origem.

### Operadores e critério de parada

- **População e gerações:** $N = 200$ indivíduos, teto de `5000` gerações.
- **Seleção:** torneio com $n_{st} = 3$ competidores (slide 73/108).
- **Recombinação:** crossover de dois pontos adaptado a permutações (*Order Crossover / OX1*), com $p_c = 0.90$, propagando o segmento sorteado e completando os demais genes sem repetição.
- **Mutação:** troca (*swap*) de dois genes distintos com probabilidade $p_m = 1\%$ (`0.01`).
- **Parada:** encerra ao atingir `max_geracoes` ou custo aceitável $\Psi(x) \le 1{,}6\,\Psi_{ref}$ (`2610,46`), em que $\Psi_{ref}$ = `1631,54` é a rota de vizinho mais próximo seguido de 2-opt (`TSPProblem.reference_route`).

### Avaliação de elitismo e moda de gerações (`experimento_caixeiro.py completo`)

15 rodadas por configuração, com as mesmas sementes sem e com elitismo:

| Elitismo ($N_e$) | Atingiram alvo | Classes modais de gerações | Média de gerações | Melhor custo | Custo médio | Pior custo |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 14/15 | 1001–1500 e 2001–2500 | 2721 | 2588,4 | 2614,0 | 2748,8 |
| 1 | 9/15 | 2001–2500, 2501–3000 e 4001–4500 | 2833 | 2588,2 | 2766,2 | 3538,2 |

Os números exatos de gerações não se repetem, por isso a moda é apresentada em classes de 500. Nesta configuração o elitismo não se mostrou necessário.

O experimento completo usa metade dos núcleos e leva vários minutos em um notebook simples.

---

## Parte 2.3 — Comparação em 50 dimensões

- **Função:** $f(x) = 10n + \sum_{i=1}^{n}(x_i^2 - 10\cos(\pi x_i))$, $n = 50$, domínio adotado $[-5.12, 5.12]^{50}$.
- **GA não canônico:** torneio de 3, SBX ($\eta = 1$, $p_c = 0.9$), mutação gaussiana ($p_m = 0.01$ por gene, $\sigma = 1$), elite 2, 1000 gerações.
- **Método de baixa memória:** Têmpera Simulada, uma coordenada por iteração, $T$ de 100 a 0,001.

10 rodadas por configuração (`resultados/comparacao/completo/resumo.csv`):

| Método | Avaliações | Média | Melhor | Tempo médio |
|---|---:|---:|---:|---:|
| GA N=20 | 20 020 | 5,895 | 0,548 | 0,18 s |
| **GA N=50** | 50 050 | **0,029** | 0,009 | 0,27 s |
| GA N=100 | 100 100 | 0,054 | 0,009 | 0,37 s |
| GA N=200 | 200 200 | 1,576 | 0,295 | 0,52 s |
| GA N=400 | 400 400 | 30,039 | 18,372 | 1,19 s |
| Têmpera | 50 050 | 0,121 | 0,083 | 1,53 s |
| Têmpera | 100 100 | 0,069 | 0,057 | 3,07 s |

$N = 50$ apresentou o melhor equilíbrio entre qualidade e custo.

---

## Relatório

O relatório está em [`relatorio/relatorio.pdf`](relatorio/relatorio.pdf). `python main.py --graficos` regenera as figuras e tabelas usadas nele em `relatorio/figuras/` e `relatorio/tabelas/`.

A base de entrada do caixeiro-viajante é `CaixeiroGruposGA.csv`, na raiz do repositório.

---

## Comandos para reproduzir

Execute na raiz do repositório (`av3-ia/`). `python main.py` roda tudo; os comandos individuais são:

```powershell
# Suíte completa de testes unitários
python -m unittest discover -s tests -v

# Parte 1 — Busca contínua
python referencias.py
python experimento.py rapido
python experimento.py completo
python experimento.py completo --verificar

# Parte 2.1 — 8 Rainhas (92 soluções)
python experimento_rainhas.py
python experimento_rainhas.py --verificar

# Parte 2.2 — Caixeiro-Viajante 3D (GA)
python experimento_caixeiro.py rapido
python experimento_caixeiro.py completo

# Parte 2.3 — Comparação em 50 dimensões
python experimento_comparacao.py rapido
python experimento_comparacao.py completo

# Figuras e tabelas do relatório
python graficos.py
python tabelas.py
```
