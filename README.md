# Detecção de fraude em cartão de crédito

Projeto do bootcamp **Bradesco – Agentes de IA: Do Zero à Prática**, da DIO.

Esse foi meu primeiro contato com código de machine learning. A ideia do projeto é treinar modelos para tentar identificar transações fraudulentas em uma base de cartão de crédito.

## O problema

Na base, só cerca de **0,17% das transações são fraude**. Quase tudo é transação normal.

Por isso, olhar só a acurácia engana. Se o modelo falasse “não é fraude” para tudo, ele acertaria quase sempre, mas não pegaria nenhuma fraude.

Então eu olhei principalmente para a classe de fraude:

- **Recall:** das fraudes reais, quantas o modelo conseguiu pegar.
- **Precisão:** do que o modelo marcou como fraude, quanto era fraude mesmo.
- **F1:** um equilíbrio entre recall e precisão.

## O que eu fiz

Li a base direto pelo link no Google Colab, usando Pandas. O arquivo CSV não está neste repositório.

Depois:

1. conferi a proporção de fraude com `value_counts(normalize=True)`;
2. criei o log do valor da compra com `np.log1p`;
3. separei treino e teste com `stratify`, para manter a proporção de fraude nos dois lados;
4. padronizei os dados com `StandardScaler` para a regressão logística.

O treino ficou com 227.845 linhas e o teste com 56.962 linhas, sendo 98 fraudes no teste.

## Modelos que comparei

Comparei dois modelos, os dois com `class_weight='balanced'` para dar mais peso à fraude, que é rara:

1. **Regressão logística**, como modelo mais simples para começar.
2. **Random Forest**, que usa várias árvores votando na resposta.

## Resultado

| Modelo | Precisão | Recall | F1 |
|---|---:|---:|---:|
| Regressão logística | 5,77% | 91,84% | 10,86% |
| Random Forest | 96,10% | 75,51% | 84,57% |

A regressão logística pegou mais fraudes, com recall de 91,84%. Mas a precisão dela foi muito baixa: só 5,77% do que ela marcou como fraude era fraude mesmo. Na prática, isso geraria muito alarme falso.

O Random Forest pegou menos fraude, 75,51%, mas quando ele marcou como fraude, acertou 96,10% das vezes. Para mim, ele ficou bem mais equilibrado, e o F1 mostra isso.

## Variáveis que mais pesaram

No Random Forest, as variáveis mais importantes foram `V4`, `V10`, `V14`, `V12` e `V11`.

Essas variáveis `V1` a `V28` já vêm transformadas na base para proteger os dados, então não dá para saber exatamente o que cada uma significa no mundo real. O que dá para ver é que o modelo usa algumas variáveis bem mais que as outras.

## O que eu fiz diferente da expert

A expert mostra também XGBoost, GridSearchCV, undersampling, oversampling e SHAP.

Eu preferi fazer uma versão menor, com dois modelos, porque ainda estou aprendendo e queria entender o que cada parte estava fazendo antes de empilhar mais algoritmo. Também não testei mudar o limiar de decisão nesta versão.

Mais para frente, depois de praticar mais Python para dados, quero voltar neste projeto e testar essas outras ideias com calma.

## Como rodar

Abra o notebook no Google Colab e rode as células em ordem. A base é lida pelo link dentro do próprio notebook.

Bibliotecas usadas: Pandas, NumPy, Matplotlib e scikit-learn.

## O que aprendi

Aprendi que, quando uma classe é muito rara, a acurácia pode parecer ótima e mesmo assim o modelo ser ruim para o problema.

Também entendi melhor a diferença entre pegar muita fraude e gerar muito alarme falso. Ainda estou fixando a leitura dessas métricas, mas esse projeto me ajudou a enxergar o processo: preparar os dados, treinar, testar e explicar o resultado.
