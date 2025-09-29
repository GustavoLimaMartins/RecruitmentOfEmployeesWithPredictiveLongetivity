# Análise Preditiva de Recrutamento (KNN e SVM)

Este projeto utiliza Machine Learning (ML) para prever o **status de colocação** (`status`) de candidatos, com base em suas características acadêmicas e experiência profissional. O script realiza a exploração, pré-processamento e modelagem dos dados, comparando a performance dos algoritmos **K-Nearest Neighbors (KNN)** e **Support Vector Machine (SVM)** com um classificador linear (`LinearSVC`).

## ⚙️ Tecnologias Utilizadas

O projeto foi desenvolvido em **Python** e utiliza as seguintes bibliotecas:

* **Pandas**: Manipulação e análise de dados.
* **Matplotlib, Seaborn, Plotly Express**: Visualização e exploração gráfica dos dados.
* **Missingno**: Análise de dados faltantes (nulos).
* **Scikit-learn (sklearn)**: Pré-processamento, codificação, divisão de dados, padronização e construção dos modelos de ML (KNN e SVM/LinearSVC).
* **NumPy**: Suporte para operações numéricas.

## 💾 Conjunto de Dados

O script carrega um arquivo chamado `Recrutamento.xlsx` (assumido como um dataset de informações de candidatos/alunos).

As colunas utilizadas incluem:

* **`ssc_p`**: Percentual no Ensino Fundamental.
* **`hsc_p`**: Percentual no Ensino Médio.
* **`degree_p`**: Percentual no Ensino Superior.
* **`workex`**: Experiência de trabalho (sim/não).
* **`specialisation`**: Especialização (ex: Mkt&Fin, Mkt&HR).
* **`salary`**: Salário (Variável com valores nulos/ausentes tratados no pré-processamento).
* **`status` (Variável Alvo)**: Status de colocação (colocado/não colocado).

## 🚀 Etapas do Projeto

O script segue um fluxo de trabalho padrão em projetos de Machine Learning:

### 1. Exploração e Limpeza de Dados

* **Inspeção Inicial**: Exibição das primeiras linhas, dimensões e tipos de dados (`.head()`, `.shape()`, `.info()`, `.describe()`).
* **Tratamento de Nulos**: Identificação e contagem de valores nulos. A coluna **`salary`** teve seus valores faltantes (`NaN`) preenchidos com **`0`**.
* **Visualização de Dados**:
    * Matriz de Nulos (`missingno.matrix`).
    * Boxplots (e.g., relação `salary` x `status`, distribuição de `hsc_p`).
    * Histograma de `hsc_p` para análise de distribuição.
    * Gráfico `Swarmplot` (`mba_p` x `status` com `workex`).
    * Gráfico `Violinplot` (`salary` x `specialisation` com `gender`).

### 2. Pré-processamento de Dados

* **Codificação de Variáveis Categóricas**:
    * **`LabelEncoder`**: Aplicado em colunas com até dois valores exclusivos (`gender`, `workex`, `specialisation`, `status`).
    * **`One-Hot Encoding (pd.get_dummies)`**: Aplicado em colunas com mais de dois valores exclusivos (`ssc_b`, `hsc_s`), gerando *dummy variables* e transformando os dados para o formato binário.
* **Análise de Correlação**: A matriz de correlação é plotada após a codificação para visualizar a relação entre as variáveis numéricas transformadas.
* **Definição de Variáveis**:
    * **$X$ (Features)**: `ssc_p`, `hsc_p`, `degree_p`, `workex`, `specialisation`.
    * **$Y$ (Target)**: `status`.

### 3. Modelagem e Avaliação

* **Divisão dos Dados**: O dataset é dividido em conjuntos de treino e teste (`train_test_split`) na proporção **85% (Treino) / 15% (Teste)**, utilizando *estratificação* na variável alvo (`status`).
* **Padronização (`StandardScaler`)**: As variáveis preditoras são padronizadas (média zero, desvio padrão um) para otimizar o desempenho dos modelos baseados em distância (KNN e SVM).

#### A. K-Nearest Neighbors (KNN)

1.  **Otimização do $K$**: É realizado um *loop* de 1 a 19 para encontrar o valor ideal de vizinhos ($K$), monitorando o **Erro Médio** (Mean Error) para cada iteração, que é visualizado em um gráfico.
2.  **Treino e Predição**: O modelo é treinado com **$K=12$** (valor escolhido a partir da análise do erro).
3.  **Avaliação**: A **Acurácia** é calculada e exibida no console.

#### B. Support Vector Machine (SVM) / LinearSVC

1.  **Otimização do $C$**: É utilizado um *Pipeline* para o `LinearSVC`. Um *loop* de 1 a 5 é executado para analisar o impacto do parâmetro de regularização **$C$**, plotando o **Erro Médio** por valor de $C$.
2.  **Treino e Predição**: O modelo é treinado usando **$C=1$** (valor escolhido a partir da análise do erro).
3.  **Avaliação**: A **Acurácia** final é calculada e exibida no console.

## 📈 Resultados (Saídas do Script)

O script irá gerar vários gráficos (`plt.show()`, `pe.violin().show()`) e imprimir no console:

1.  Informações e estatísticas básicas do dataset.
2.  Acurácia do modelo **KNN** treinado com $K=12$.
3.  Acurácia do modelo **SVM (LinearSVC)** treinado com $C=1$.
