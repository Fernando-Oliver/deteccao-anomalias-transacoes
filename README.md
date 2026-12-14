# Detecção de anomalias em transações de cartão de crédito

Projeto desenvolvido no bootcamp **Bradesco – Agentes de IA: Do Zero à Prática** (DIO), no módulo de estruturas e automação em Python.

O objetivo é treinar modelos de classificação para identificar transações fraudulentas em uma base de cartão de crédito fortemente desbalanceada, avaliando os modelos pelas métricas adequadas a esse tipo de problema — e não pela acurácia.

## O problema: desbalanceamento

Na base utilizada, apenas cerca de **0,17% das transações são fraude** (`Class = 1`); os outros ~99,83% são transações normais (`Class = 0`).

Isso torna a acurácia uma métrica enganosa: um modelo que respondesse "não é fraude" para todas as transações acertaria ~99,83% das vezes e, ainda assim, não detectaria nenhuma fraude. Por isso, a avaliação deste projeto olha para a classe de fraude com três métricas:

- **Recall:** das fraudes reais, quantas o modelo encontrou. Deixar uma fraude passar é o erro mais caro aqui.
- **Precisão:** das transações marcadas como fraude, quantas eram fraude de verdade. Alarme falso em excesso bloqueia cliente honesto.
- **F1:** o equilíbrio entre recall e precisão.

## Dados

- Base de transações de cartão de crédito lida diretamente pelo link, com `pd.read_csv(url)` — o arquivo CSV não é enviado ao repositório.
- `Time`: momento da transação.
- `Amount`: valor da transação.
- `Class`: resposta — `1` para fraude, `0` para transação normal.
- `V1` a `V28`: variáveis transformadas por PCA para proteger a privacidade dos dados; por isso não têm nome interpretável (não dá para dizer, por exemplo, que `V4` é "horário" ou "valor").

## Preparação

1. Exploração com Pandas, incluindo a proporção de fraude com `value_counts(normalize=True)`.
2. Criação do log do valor com `np.log1p`, para comprimir os valores extremos de compra.
3. Padronização das variáveis com `StandardScaler`, colocando tudo na mesma escala.
4. Separação em treino e teste (80%/20%) com `stratify`, mantendo a mesma proporção de fraude nos dois conjuntos — sem isso, o conjunto de teste poderia ficar quase sem fraudes e a avaliação mentiria.
   - Treino: 227.845 linhas.
   - Teste: 56.962 linhas, com 98 fraudes.

## Modelos comparados

Foram treinados dois modelos, os dois com `class_weight='balanced'`, ou seja, com peso maior para a classe de fraude, porque ela é rara:

1. **Regressão logística** — modelo simples, usado como referência (baseline).
2. **Random Forest** — conjunto de árvores de decisão que votam na classificação final.

## Resultados (classe de fraude, no conjunto de teste)

| Modelo | Precisão | Recall | F1 |
|---|---|---|---|
| Regressão logística | 5,77% | 91,84% | 10,86% |
| Random Forest | 96,10% | 75,51% | 84,57% |

### Como li esses números

- A **regressão logística** encontrou 91,84% das fraudes reais (recall alto), mas só 5,77% do que ela marcou como fraude era fraude de verdade (precisão muito baixa). Na prática, ela geraria uma quantidade enorme de alarmes falsos.
- O **Random Forest** encontrou 75,51% das fraudes e, do que marcou como fraude, 96,10% era fraude mesmo. É um equilíbrio muito melhor entre pegar fraude e não bloquear cliente honesto, como mostra o F1 de 84,57% contra 10,86% do baseline.
- A acurácia dos dois modelos é alta porque quase tudo é transação normal; ela não foi usada para escolher o modelo.

## O que pesou na decisão do modelo

Pela importância das variáveis do Random Forest, as colunas que mais influenciaram a classificação foram:

| Variável | Importância |
|---|---|
| V4 | 14,84% |
| V10 | 14,78% |
| V14 | 13,90% |
| V12 | 9,15% |
| V11 | 8,75% |

Como `V1` a `V28` são resultado de PCA, esses nomes não têm significado de negócio direto; a leitura correta é que o modelo concentra a decisão em poucas variáveis transformadas, e não em todas igualmente.

## O que fiz diferente da expert

A aula apresenta também técnicas mais avançadas (XGBoost, `GridSearchCV`, undersampling/oversampling e SHAP detalhado). Nesta entrega, optei conscientemente pela **versão mínima bem explicada**: dois modelos comparados pelas métricas certas para um problema desbalanceado, com a explicação pela importância das variáveis.

Motivo: foi meu primeiro contato com código de machine learning, e preferi entender de verdade cada etapa — exploração, preparação, treino, avaliação e explicação — a empilhar algoritmos sem saber justificar os números. As técnicas avançadas ficam como evolução natural do projeto, depois de fixar a base de Python para dados.

Também não ajustei o limiar de decisão nesta versão (mantive o padrão de 0,5). Baixar o limiar para 0,3 é o próximo teste planejado: a expectativa é aumentar o recall (pegar mais fraudes) ao custo de mais alarmes falsos, e a escolha final depende de quanto alarme falso a operação aceita.

## Como rodar

1. Abra o notebook no Google Colab.
2. Rode as células em ordem, do início ao fim. A base é lida pelo link dentro do próprio notebook; nenhum arquivo precisa ser enviado.
3. Bibliotecas usadas: Pandas, NumPy, Matplotlib e scikit-learn.

## Aprendizados

- Em problema desbalanceado, a métrica certa vale mais que o algoritmo mais avançado.
- Dar peso maior à classe rara (`class_weight='balanced'`) e manter a proporção na separação treino/teste (`stratify`) mudam completamente a qualidade da avaliação.
- Recall e precisão puxam para lados opostos: pegar mais fraude geralmente significa mais alarme falso. A decisão é de negócio, não só de modelo.
