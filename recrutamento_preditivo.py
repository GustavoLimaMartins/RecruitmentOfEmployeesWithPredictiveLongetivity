# Importando as bibliotecas de manipulação e tratamento científico dos dados
import pandas as pd
import missingno as msno
import matplotlib.pyplot as plt
import seaborn as sb
import plotly_express as pe
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
# Carregando o conjunto de dados para o algoritmo
recrutamento = pd.read_excel('KNN e SVM/Recrutamento.xlsx').drop(columns='sl_no', axis=1)
# Análise superficial das n primeiras linhas do conjunto
print(recrutamento.head())
# Retorna o número de linhas x colunas da matriz
print(recrutamento.shape)
# Informa quais valores exclusivos estão presentes num atributo '.atrib'
print(set(recrutamento.status))
# Análise de estatística básica acerca das colunas quantitativas discretas e contínuas
print(recrutamento.describe())
# Tipagem de dados e contagem de não-nulos por atributo
print(recrutamento.info())
# Plotagem gráfica de ruído ou nulos no conjunto de dados
msno.matrix(recrutamento)
plt.show()
# Contabilização da quantidade de nulos por atributo
print(recrutamento.isnull().sum())
# Plotagem relacional em boxplot dos dados por atributos (intervalo representativo, concentração e outliers)
sb.boxplot(x='status', y='salary', data=recrutamento, palette='hls')
plt.show()
# Filtrar atributo e substituir valores nulos
recrutamento['salary'].fillna(value=0, inplace=True)
# Plotagem individual em boxplot dos dados por atributo (intervalo representativo, concentração e outliers)
sb.boxplot(y=recrutamento['hsc_p'])
plt.show()
# Plotagem de histograma para validação de curva gaussiana (normal) e distância dos outliers
sb.histplot(data=recrutamento, x='hsc_p')
plt.show()

# Plotagem estilizada
sb.set_theme(style='whitegrid', palette='muted')
ax=sb.swarmplot(data=recrutamento, x='mba_p', y='status', hue='workex')
plt.show()

# Plotagem em distribuição violino
pe.violin(recrutamento, y='salary', x='specialisation', color='gender', box=True, points='all').show()

# Matriz de correlação
'''
mx_corr = recrutamento.corr(numeric_only=True).round(2)
fig, ax = plt.subplots(figsize=(8,8))
sb.heatmap(data=mx_corr, annot=True, linewidths=5, ax=ax)
plt.show()
'''

# Codificação de valores qualitativos nominais para valores inteiros (até 2 valores exclusivos) 
col_two_values_str = ['gender', 'workex', 'specialisation', 'status']
lbl_enc_le = LabelEncoder()
for col in col_two_values_str:
    recrutamento[col] = lbl_enc_le.fit_transform(recrutamento[col])

# Codificação de valores qualitativos nominais para valores binários (mais de 2 valores exclusivos) 
col_more_a_than_two_values_str = ['ssc_b', 'hsc_s']
recrutamento_final_dummies = pd.get_dummies(recrutamento.drop(columns=['salary', 'hsc_b', 'degree_t'], axis=1), columns=col_more_a_than_two_values_str, drop_first=False, prefix=['dummy_ssb', 'dummy_hsc'], dtype=int)
print(recrutamento_final_dummies.info())

# Matriz de correlação
mx_corr = recrutamento_final_dummies.corr().round(2)
fig, ax = plt.subplots(figsize=(8,8))
sb.heatmap(data=mx_corr, annot=True, linewidths=5, ax=ax)
plt.show()

x = recrutamento_final_dummies[['ssc_p', 'hsc_p', 'degree_p', 'workex', 'specialisation']]
y = recrutamento_final_dummies['status']

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import numpy as np

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.15, random_state=42, stratify=y)
scaler = StandardScaler()
scaler.fit(X_train)

X_train_scaler = scaler.transform(X_train)
X_test_scaler = scaler.transform(X_test)

errors = []
for i in range(1,20):
    knn = KNeighborsClassifier(n_neighbors=i)
    knn.fit(X_train_scaler, y_train)
    predicts_knn = knn.predict(X_test_scaler)
    errors.append(np.mean(predicts_knn != y_test))

plt.plot(range(1,20), errors, color='red', linestyle='dashed', marker='o', markerfacecolor='blue', markersize=10)
plt.title('Erro médio para K')
plt.xlabel('Valor de K')
plt.ylabel('Erro médio')
plt.show()

modelo = KNeighborsClassifier(n_neighbors=12)
modelo.fit(X_train_scaler, y_train)
y_predito = modelo.predict(X_test)

print(f'{accuracy_score(y_test, y_predito):.2f}')

from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

errors = []
for i in range(1,6):
    svm = Pipeline(
        [
            ("linear_svc", LinearSVC(C=i))
        ]
    )

    svm.fit(X_train_scaler, y_train)
    predicts_svm = svm.predict(X_test_scaler)
    errors.append(np.mean(predicts_svm != y_test))
    
plt.plot(range(1,6), errors, color='red', linestyle='dashed', marker='o', markerfacecolor='blue', markersize=10)
plt.title('Erro médio para C')
plt.xlabel('Valor de C')
plt.ylabel('Erro médio')
plt.show()

svm = Pipeline(
        [
            ("linear_svc", LinearSVC(C=1))
        ]
    )

svm.fit(X_train_scaler, y_train)
predicts_svm = svm.predict(X_test_scaler)

print(accuracy_score(y_test, predicts_svm))
