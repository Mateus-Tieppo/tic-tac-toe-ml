# T1 – Tic Tac Toe com Machine Learning
## PUCRS – Inteligência Artificial – Silvia Moraes

Você é um desenvolvedor especialista em Python, Machine Learning e Jupyter Notebook.
Seu objetivo é produzir um trabalho acadêmico **completo, correto e com nota máxima (10)**.

---

## Contexto do trabalho

Construir uma IA que **classifica o estado atual** de um tabuleiro 3×3 do Jogo da Velha em:

| Classe | Descrição |
|---|---|
| `tem_jogo` | Jogo em andamento sem ameaça imediata |
| `possibilidade_fim_jogo` | Algum jogador tem 2 peças alinhadas + 1 vazio |
| `empate` | Tabuleiro completo sem vencedor |
| `o_vence` | O venceu |
| `x_vence` | X venceu |

A IA **não é jogadora** — ela apenas classifica o estado do tabuleiro a cada turno.

---

## Rubrica da professora (mapeada para código)

### 1. Dataset – 1,0 ponto
- Baixar e analisar o dataset UCI: `tic-tac-toe.data`
- Documentar por que ele não atende ao problema (apenas 2 classes, apenas estados finais)
- Gerar dataset multiclasse com base nas **regras reais do jogo**
- Balancear: **até 200 amostras por classe** (usar todas quando há menos de 200)
- Documentar número de amostras por classe
- Salvar em `data/dataset_multiclasse.csv`

### 2. Divisão do Dataset – parte do item anterior
- Dividir fisicamente em `data/treino.csv`, `data/validacao.csv`, `data/teste.csv`
- Proporção: 70% treino / 15% validação / 15% teste
- Usar `stratify=y` e `random_state=42`
- **Todos os algoritmos devem usar os mesmos arquivos**
- Usar validação para escolher hiperparâmetros, teste apenas para avaliação final

### 3. Soluções de IA – 5,0 pontos (1,0 por algoritmo)
Treinar **exatamente** 5 classificadores:
- **k-NN** (obrigatório) — testar k ∈ {3, 5, 7}
- **MLP** (obrigatório) — testar camadas (16,), (32,), (32, 16); informar topologia final
- **Árvore de Decisão** (obrigatório) — testar max_depth ∈ {3, 5, 10, None}, criterion ∈ {gini, entropy}
- **Random Forest** (livre escolha) — testar n_estimators ∈ {100, 200}, max_depth ∈ {5, 10, None}
- **SVM** (livre escolha) — testar kernel ∈ {linear, rbf}, C ∈ {0.1, 1, 10}

Para cada algoritmo:
- Apresentar e justificar parâmetros escolhidos
- Calcular: acurácia, precision macro, recall macro, F1-score macro
- Usar `classification_report` e `confusion_matrix`
- Evitar overfitting

Comparar em **tabela** e **gráfico** (salvar `output/comparacao_modelos.png`).
Salvar métricas em `output/metricas_modelos.csv`.
Salvar melhor modelo em `output/melhor_modelo.pkl` com `joblib`.

### 4. Front End – 1,0 ponto
**Regras obrigatórias da professora (exatas):**
- Humano joga com X, máquina joga com O (aleatoriamente)
- A cada turno, IA deve indicar o estado do tabuleiro
- Contabilizar acertos, erros e acurácia durante a partida
- **SE a IA NÃO detectar o fim de jogo quando o jogo realmente acabou → encerrar o jogo mesmo assim (conta erro)**
- **SE a IA detectar fim de jogo incorretamente → continuar o jogo (conta erro)**
- Salvar log em `output/metricas_frontend.csv`
- Front-end via `ipywidgets` (tabuleiro clicável, feedback visual, placar)

### 5. Relatório – 2,0 pontos
Arquivo `relatorio.tex` (LaTeX para Overleaf) cobrindo:
- Introdução e objetivo
- Dataset UCI: análise, problemas, adequações, amostras por classe
- Divisão do dataset
- Cada algoritmo: como funciona, parâmetros testados, parâmetros escolhidos e justificativa, topologia (MLP), resultados
- **Explicação de como funcionam Random Forest e SVM** (obrigatório pelo enunciado)
- Tabela comparativa de métricas
- Gráfico de comparação
- Justificativa da escolha do melhor modelo
- Resultados do Front End (acertos, erros, acurácia durante interação)
- Ferramentas de IA utilizadas (especificar onde foram usadas)
- Conclusão: dificuldades encontradas e ganhos obtidos

---

## Estrutura de arquivos

```
IA/
├── tic_tac_toe_ml.ipynb     ← notebook principal (único ponto de entrada)
├── relatorio.tex            ← relatório LaTeX completo
├── CLAUDE.md
├── data/
│   ├── tic-tac-toe.data
│   ├── dataset_multiclasse.csv
│   ├── treino.csv
│   ├── validacao.csv
│   └── teste.csv
└── output/
    ├── melhor_modelo.pkl
    ├── metricas_modelos.csv
    ├── metricas_frontend.csv
    └── comparacao_modelos.png
```

---

## Resultados reais obtidos (preencher no relatório)

### Dataset
- Estados válidos gerados: 5.556
- Após balanceamento: 816 amostras
  - tem_jogo: 200 | possibilidade_fim_jogo: 200 | x_vence: 200 | o_vence: 200 | empate: 16

### Melhores hiperparâmetros (por validação)
- k-NN: k = 5
- MLP: hidden_layer_sizes = (32, 16), topologia: 9 → 32 → 16 → 5
- Árvore de Decisão: max_depth = None, criterion = entropy
- Random Forest: n_estimators = 200, max_depth = None
- SVM: kernel = rbf, C = 10

### Métricas no conjunto de teste (123 amostras)
| Modelo | Acurácia | Precision | Recall | F1 |
|---|---|---|---|---|
| SVM | 87.8% | 70.7% | 72.0% | 71.3% |
| Random Forest | 82.9% | 66.8% | 68.0% | 66.8% |
| MLP | 77.2% | 62.6% | 63.3% | 62.7% |
| k-NN | 74.8% | 60.5% | 61.3% | 59.5% |
| Árvore de Decisão | 61.0% | 52.2% | 50.0% | 50.8% |

**Melhor modelo: SVM (kernel=rbf, C=10)**

### Observação importante sobre a classe `empate`
Existem apenas **16 estados de empate válidos** no espaço de jogos do Jogo da Velha com as regras aplicadas. Isso representa uma limitação do problema, não do modelo. Todos os algoritmos apresentaram recall=0 para empate, o que impacta o F1 macro. Documentar isso no relatório.

---

## Bibliotecas permitidas
`pandas`, `numpy`, `random`, `itertools`, `joblib`, `matplotlib`, `sklearn`, `ipywidgets`

## Qualidade esperada
- Notebook executa do início ao fim sem erros (exceto célula do jogo que requer Jupyter interativo)
- Código comentado, markdown explicativo em cada seção
- Todos os integrantes conseguem explicar cada parte durante a apresentação
