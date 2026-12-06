# av3-ia

Trabalho AV3 de Inteligência Artificial (UNIFOR): busca e otimização meta-heurística.
Escopo implementado até o momento: **issues #01 a #11** (Parte 1 contínua, Parte 2.1 — 8 rainhas e Parte 2.2 — caixeiro-viajante 3D).

Implementado e verificado localmente em Python 3.12.5 (Parte 1) e Python 3.13.14 (Parte 2), usando somente a biblioteca padrão. Nenhuma biblioteca de algoritmos de otimização é utilizada. Não há dependências a instalar.

## Status das issues

| Escopo | Issues | Status |
|---|---|---|
| Parte 1 — Busca contínua (HC, LRS, GRS, 6 funções, modas e parâmetros) | #01 a #07 | Concluído |
| Parte 2.1 — 8 Rainhas (Têmpera Simulada + coleta das 92 soluções e custo) | #08 e #09 | Concluído |
| Parte 2.2 — Caixeiro-Viajante 3D (dados, custo, GA, moda e elitismo) | #10 e #11 | Concluído |
| Parte 2.3 — Comparação em $n=50$ (GA não canônico SBX/Gaussiana vs. baixa memória) | Pendente | A fazer |
| Consolidação — Unificação em `main.py`, limpeza e relatório final | Pendente | A fazer |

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
- **Saídas:**
  - `resultados/`: CSVs e metadados das execuções locais (`rapido/`, `completo/`, `rainhas/` e `caixeiro/`).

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

- **HC:** começa no limite inferior de cada variável. Usa distância euclidiana (`L2`) em 8 direções normalizadas e dois raios (`epsilon` e `epsilon/2`), até 16 candidatos por iteração, avançando apenas com melhora estrita.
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

Varredura de parâmetros (`6.600` rodadas, `resultados/completo/parametros_menores.csv`): menores valores testados aprovados: **f1/HC $\varepsilon=0.2$**, **f1/LRS $\sigma=0.5$** e **f3/HC $\varepsilon=1.0$**.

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
| Tempo total | 5,33 s |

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

- **População e gerações:** $N = 60$ indivíduos, teto de `500` gerações.
- **Seleção:** torneio com $n_{st} = 3$ competidores (slide 73/108).
- **Recombinação:** crossover de dois pontos adaptado a permutações (*Order Crossover / OX1*), com $p_c = 0.90$, propagando o segmento sorteado e completando os demais genes sem repetição.
- **Mutação:** troca (*swap*) de dois genes distintos com probabilidade $p_m = 1\%$ (`0.01`).
- **Parada (slide 77/108 — ref. slide 31/61 no enunciado):** encerra ao atingir `max_geracoes` ou custo aceitável $\Psi(x) \le \Psi(x^*) + \epsilon$ (referência independente 2-opt = `1715.74`, limiar aceitável configurado em `6000.0`).

### Avaliação de elitismo e moda de gerações (`experimento_caixeiro.py completo`)

Executado com 15 rodadas pareadas por configuração (`semente_base=20261206`), variando $N_e \in \{0, 1, 2, 5, 10\}$:

| Elitismo ($N_e$) | Atingiram alvo | Taxa de sucesso | Moda de gerações (sucesso) | Média de gerações | Custo médio | Melhor custo | Tempo total |
|---:|---:|---:|---|---:|---:|---:|---:|
| **0** | **14/15** | **93,33%** | `[144]` (freq. 2) | **156,14** | **5975,88** | 5932,38 | 13,66 s |
| 1 | 10/15 | 66,67% | `[106]` (freq. 2) | 160,40 | 6086,25 | 5915,78 | 19,45 s |
| 2 | 7/15 | 46,67% | Empate (freq. 1) | 185,71 | 6175,67 | 5922,05 | 23,71 s |
| 5 | 3/15 | 20,00% | Empate (freq. 1) | 314,67 | 6455,45 | 5856,80 | 29,99 s |
| 10 | 5/15 | 33,33% | Empate (freq. 1) | 259,40 | 6561,42 | 5918,77 | 24,51 s |

**Conclusão observada:** com $p_m = 1\%$ em 160 cidades, a inclusão de elitismo reduziu a diversidade populacional e aumentou a convergência prematura; a configuração sem elitismo ($N_e = 0$) obteve o melhor equilíbrio entre taxa de sucesso, custo médio e tempo.

Arquivos gerados: `resultados/caixeiro/completo/rodadas.csv`, `resumo_elitismo.csv` e `metadados.json`.

---

## Comandos para reproduzir

Execute na raiz do repositório (`av3-ia/`):

```powershell
# Suíte completa de testes unitários (25 testes: Parte 1 + 8 Rainhas + Caixeiro)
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
```

---

## Próximas etapas (para finalizar o trabalho)

1. **Parte 2.3 — Comparação em $n = 50$:**
   - Minimizar $f(x) = 10n + \sum_{i=1}^{n}(x_i^2 - 10\cos(\pi x_i))$ com $n = 50$ (atenção ao $\pi x_i$ em vez de $2\pi x_i$, e documentar o domínio adotado, ex.: $[-5.12, 5.12]^{50}$).
   - Implementar **GA não canônico em ponto flutuante** com recombinação **SBX ($\eta = 1$)** (slides 99–101/108) e **mutação gaussiana** (slides 103–104/108), analisando diferentes tamanhos de população ($N$) quanto a convergência e custo computacional.
   - Comparar o GA com um método de busca de baixo consumo de memória visto em sala (ex.: LRS ou Têmpera Simulada contínua).
2. **Unificação e limpeza do projeto (`main.py`):**
   - Atualmente cada etapa possui seu próprio script de execução (`experimento.py`, `experimento_rainhas.py`, `experimento_caixeiro.py`) e arquivos de teste/validação separados em `tests/`.
   - Ao finalizar a Parte 2.3, criar um **`main.py` único na raiz** para orquestrar a execução de todas as etapas, rodar a validação/testes e auditar os resultados a partir de um único comando (ex.: `python main.py` ou `python main.py --verificar`), limpando eventuais scripts auxiliares ou arquivos temporários antes da entrega final.
3. **Relatório técnico (Seção 5 do enunciado):**
   - Consolidar todas as tabelas, gráficos e análises no modelo do curso (Título, Resumo, Introdução, Metodologia, Resultados, Conclusões e Referências).