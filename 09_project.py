#!/usr/bin/env python
# coding: utf-8

# 
# **Comentario del Revisor**
# 
# Hola!
# 
# Soy Juan Manuel Romero, pero siéntete libre de llamarme Juanma. Soy code reviewer en Tripleten y hoy estaré revisando tu entrega.
# 
# Para simular la dinámica de un ambiente de trabajo, si veo algún error, en primer instancia solo los señalaré, dándote la oportunidad de encontrarlos y corregirlos por tu cuenta. En un trabajo real, el líder de tu equipo hará una dinámica similar. En caso de que no puedas resolver la tarea, te daré una información más precisa en la próxima revisión. 
# 
# Solo un aviso rápido: cuando estés revisando el proyecto, por favor deja mis comentarios originales tal como están. De esta manera, podemos seguir fácilmente el progreso y asegurarnos de que no se nos pase nada por alto. Y, si realizas algún cambio basado en mis comentarios, sería genial si pudieras resaltar esas actualizaciones para que se destaquen.
# 
# Puedes encontrar mis comentarios en cajas verdes, amarillas o rojas como estas:
# 
# <div class="alert alert-block alert-success"> 
# <b>Comentario del Revisor</b> <a class="tocSkip"></a>
# 
# Éxito. Todo se ha hecho correctamente.
# 
# </div>
# 
# 
# <div class="alert alert-block alert-warning"> 
# <b>Comentario del Revisor</b> <a class="tocSkip"></a>
# 
# Observaciones. Algunas recomendaciones.
# 
# </div> 
# 
# 
# <div class="alert alert-block alert-danger">
# <b>Comentario del Revisor</b> <a class="tocSkip"></a>
# 
# Requiere corrección. El bloque requiere algunas correcciones. El trabajo no puede ser aceptado con los comentarios en rojo.
# 
# </div>
# 
# Puedes responderme usando esto:
# 
# <div class="alert alert-block alert-info"> <b>Respuesta del estudiante.</b> <a class="tocSkip"></a> </div>

# # Descripción del proyecto
# 
# La compañía móvil Megaline no está satisfecha al ver que muchos de sus clientes utilizan planes heredados. Quieren desarrollar un modelo que pueda analizar el comportamiento de los clientes y recomendar uno de los nuevos planes de Megaline: Smart o Ultra.
# 
# Tienes acceso a los datos de comportamiento de los suscriptores que ya se han cambiado a los planes nuevos (del proyecto del sprint de Análisis estadístico de datos). Para esta tarea de clasificación debes crear un modelo que escoja el plan correcto. Como ya hiciste el paso de procesar los datos, puedes lanzarte directo a crear el modelo.
# 
# Desarrolla un modelo con la mayor exactitud posible. En este proyecto, el umbral de exactitud es 0.75. Usa el dataset para comprobar la exactitud.

# ## Descripción de datos
# 
# Cada observación en el dataset contiene información del comportamiento mensual sobre un usuario. La información dada es la siguiente:
# 
# сalls — número de llamadas,
# 
# minutes — duración total de la llamada en minutos,
# 
# messages — número de mensajes de texto,
# 
# mb_used — Tráfico de Internet utilizado en MB,
# 
# is_ultra — plan para el mes actual (Ultra - 1, Smart - 0).
# 
# 
# ## Instrucciones del proyecto.
# 
# Paso 1. Análisis exploratorio de datos (Python). Abre y examina el archivo de datos. Dirección al archivo:/datasets/users_behavior.csv Descarga el dataset
# 
# Paso 2. Segmenta los datos fuente en un conjunto de entrenamiento, uno de validación y uno de prueba.
# 
# Paso 3. Investiga la calidad de diferentes modelos cambiando los hiperparámetros. Describe brevemente los hallazgos del estudio.
# 
# Paso 4. Comprueba la calidad del modelo usando el conjunto de prueba.
# 
# Paso 5. Tarea adicional: haz una prueba de cordura al modelo. Estos datos son más complejos que los que habías usado antes así que no será una tarea fácil. Más adelante lo veremos con más detalle.

# ### Paso 1.  Análisis exploratorio de datos (Python). Abre y examina el archivo de datos. 
# 
# Para estos dos datasets ahora necesitas:
# 
# Importar los archivos
# 
# Estudiar los datos que contienen
# 
# Asegurarte de que los tipos de datos sean correctos
# 
# Sacar conclusiones basadas en cada gráfico y explicar los resultados

# In[1]:


# Carga de librerías
import pandas as pd
from sklearn import set_config
set_config(print_changed_only=False)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


# In[2]:


# Importación de users_bh_df
users_bh_df = pd.read_csv('/datasets/users_behavior.csv')


# In[3]:


# Información general de company_df
users_bh_df.info()


# <div class="alert alert-block alert-success"> 
# <b>Comentario del Revisor #1</b> <a class="tocSkip"></a>
# 
# Buen trabajo! Has utilizado métodos como _info()_, _head()_ o _describe()_ para analizar los datos. Estos métodos te permiten entender la estructura de los datos, los tipos de variables, la presencia de valores faltantes y obtener una descripción estadística general.
# 
# </div>

# In[4]:


# Revisión de filas duplicadas de users_bh_df
print("Filas duplicadas: ",users_bh_df.duplicated().sum())


# <div class="alert alert-block alert-success"> 
# <b>Comentario del Revisor #1</b> <a class="tocSkip"></a>
# 
# Comprobar duplicados es siempre un paso importante.
# 
# </div>

# In[5]:


users_bh_df


# Comentarios Paso 1. 
# 
# Se hace la importación de los datos, revisión de nombres y contenido de columnas, número de filas, tipo de datos y filas duplicadas.
# 
# En este caso, la columna objetivo ya se integra como "is_ultra" que será nuestra clasificacion para el análisis.

# ### Paso 2. Segmenta los datos fuente en un conjunto de entrenamiento, uno de validación y uno de prueba.

# In[6]:


# Separación de dataframes (train)
df_train, df_valid_test = train_test_split(users_bh_df, test_size=0.40, random_state=12345)
# Separación de dataframes (valid y test)
df_valid, df_test = train_test_split(df_valid_test, test_size=0.50, random_state=12345)


# <div class="alert alert-block alert-success"> 
# <b>Comentario del Revisor #1</b> <a class="tocSkip"></a>
# 
# Excelente! Has dividido correctamente los datos en tres conjuntos, _train_, _validation_ y _test_, utilizando correctamente _train_test_split_ dos veces para dividir los datos.
#     
# Además, el tamaño elegido para los conjuntos es el esperado.
# 
# </div>

# In[7]:


df_train


# In[8]:


df_valid


# In[9]:


df_test


# Comentarios Paso 2. 
# 
# Se optó por considerar el 60% para el conjunto de entrenamiento, 20% para validación y 20% para prueba basados en la pseudoaleatoriedad de random state.
# 
# Se presentan los 3 dataframes derivados del total de 3214 filas del DF original.

# <div class="alert alert-block alert-warning"> 
# <b>Comentario del Revisor #1</b> <a class="tocSkip"></a>
# 
# Puedes utilizar _shape_ para ver las dimensiones en vez de imprimir todo el dataset.
# 
# </div>

# ### Paso 3. Investiga la calidad de diferentes modelos cambiando los hiperparámetros. Describe brevemente los hallazgos del estudio.

# In[10]:


# Definición de características y objetivos
features_train = df_train.drop('is_ultra', axis=1)
target_train = df_train['is_ultra']
features_valid = df_valid.drop('is_ultra', axis=1)
target_valid = df_valid['is_ultra']
features_test = df_test.drop('is_ultra', axis=1)
target_test = df_test['is_ultra']


# <div class="alert alert-block alert-success"> 
# <b>Comentario del Revisor #1</b> <a class="tocSkip"></a>
# 
# Has ajustado correctamente los hiperparámetros, lo que es una excelente práctica. Ajustar los hiperparámetros permite optimizar el modelo para obtener el mejor rendimiento posible.
# 
# </div>

# In[11]:


# Modelo de árbol de decisión aplicado a datos de validación
for depth in range(1,6):
    model_dtc = DecisionTreeClassifier(random_state=12345, max_depth=depth)
    model_dtc.fit(features_train, target_train)
    valid_predictions = model_dtc.predict(features_valid)
    print("max_depth =", depth, ": ", end='')
    print(accuracy_score(target_valid, valid_predictions))


# <div class="alert alert-block alert-success"> 
# <b>Comentario del Revisor #1</b> <a class="tocSkip"></a>
# 
# Genial! Consideraste varios modelos para el ajuste. Probar diferentes enfoques es clave en el aprendizaje automático, ya que diferentes modelos pueden capturar patrones de forma distinta. Comparar varios modelos te asegura que encuentres el que mejor se ajusta a los datos.
# 
# </div>

# In[12]:


# Modelo de bosque aleatorio aplicado a datos de validación
best_score = 0
best_est = 0
for est in range(1, 11):
    model_rfc = RandomForestClassifier(random_state=12345, n_estimators=est)
    model_rfc.fit(features_train, target_train)
    score = model_rfc.score(features_valid, target_valid) 
    if score > best_score:
        best_score = score
        best_est = est

print("Exactitud del mejor modelo en el conjunto de validación (con n_estimators = {}): {}".format(best_est, best_score))


# In[13]:


# Modelo de regresión logística aplicado a datos de validación
model_lr = LogisticRegression(random_state=12345, solver='liblinear')
model_lr.fit(features_train, target_train)

score_train = model_lr.score(features_train, target_train)
score_valid = model_lr.score(features_valid, target_valid)

print("Exactitud del modelo de regresión logística en el conjunto de entrenamiento:", score_train)
print("Exactitud del modelo de regresión logística en el conjunto de validación:", score_valid)


# <div class="alert alert-block alert-success"> 
# <b>Comentario del Revisor #1</b> <a class="tocSkip"></a>
# 
# Has entrenado el modelo únicamente con el conjunto de entrenamiento, lo que es exactamente lo que se debe hacer. Este conjunto contiene los datos con los que el modelo aprende los patrones, y no debe utilizar otros conjuntos durante el entrenamiento.
# 
# Luego, has validado correctamente el modelo utilizando solo el conjunto de validación. Esta es una práctica esencial para ajustar los hiperparámetros y comparar diferentes modelos sin introducir sesgos.
# 
# Finalmente, no utilizaste el conjunto de test durante la comparación de los modelos. Es crucial reservar este conjunto para la etapa final, asegurando que el modelo se evalúe en datos completamente nuevos y sin sesgos.
# 
# 
# </div>

# Comentarios Paso 3. 
# 
# Se desarrollan 3 modelos (árbol de decisión, bosque aleatorio y regresión logística) para determinar cuál de ellos nos ayuda a aproximarnos al umbral de exactitud del 0.75, requerido como objetivo del caso práctico, siendo el modelo de regresión logística que tanto en el conjunto de entrenamiento como de validación abunda dicho umbral.
# 
# Se toma para la aplicación al conjunto de prueba.

# <div class="alert alert-block alert-success"> 
# <b>Comentario del Revisor #1</b> <a class="tocSkip"></a>
# 
# Has documentado los resultados de manera clara.
# 
# </div>

# ### Paso 4. Comprueba la calidad del modelo usando el conjunto de prueba.

# In[14]:


# Modelo de árbol de decisión aplicado a datos de prueba
for depth in range(1,6):
    model_dtc = DecisionTreeClassifier(random_state=12345, max_depth=depth)
    model_dtc.fit(features_train, target_train)
    test_predictions = model_dtc.predict(features_test)
    print("max_depth =", depth, ": ", end='')
    print(accuracy_score(target_test, test_predictions))


# <div class="alert alert-block alert-warning"> 
# <b>Comentario del Revisor #1</b> <a class="tocSkip"></a>
# 
# En esta etapa no es correcto realizar un ajuste de hiperparámetros. Precisamente la parte anterior, donde utilizas el conjunto de validación, es donde seleccionas los mejores hiperparámetros. Aquí, simplemente se entrena el modelo final con los mejores hiperparámetros encontrados anteriormente y se testea con el conjunto de test para ver si el modelo generaliza bien con datos no vistos anteriormente. 
# 
# </div>

# In[15]:


# Modelo de bosque aleatorio aplicado a datos de prueba
best_score = 0
best_est = 0
for est in range(1, 11):
    model_rfc = RandomForestClassifier(random_state=12345, n_estimators=est)
    model_rfc.fit(features_train, target_train)
    score = model_rfc.score(features_test, target_test)
    if score > best_score:
        best_score = score
        best_est = est

print("Exactitud del mejor modelo en el conjunto de prueba (con n_estimators = {}): {}".format(best_est, best_score))


# Comentarios Paso 4. 
# 
# A pesar de declinar los modelos de árbol de decisión y bosque aleatorio, se hace la aplicacion de ambos al modelo de prueba para efectos de confirmar la decisión de regresión logística como modelo elegido.
# 
# Comprobamos que los umbrales en ambos casos no se hacercan al 0.75.

# <div class="alert alert-block alert-success"> 
# <b>Comentario del Revisor #1</b> <a class="tocSkip"></a>
# 
# Excelente! Has logrado una precisión (_accuracy_) superior a 0.75, tal como se pide.
# 
# </div>

# ### Paso 5. Tarea adicional: haz una prueba de cordura al modelo. Estos datos son más complejos que los que habías usado antes así que no será una tarea fácil. Más adelante lo veremos con más detalle.

# In[16]:


# Modelo de regresión logística aplicado a datos de prueba
model_lr = LogisticRegression(random_state=12345, solver='liblinear')
model_lr.fit(features_train, target_train)

score_train = model_lr.score(features_train, target_train)
score_test = model_lr.score(features_test, target_test)

print("Exactitud del modelo de regresión logística en el conjunto de entrenamiento:", score_train)
print("Exactitud del modelo de regresión logística en el conjunto de prueba:", score_test)


# In[17]:


predictions_test = model_lr.predict(features_test)


# In[18]:


def error_count(answers, predictions):
    count = 0
    for i in range(len(answers)):
        if answers[i] != predictions[i]:
            count += 1
    return count, count / len(answers)

print('Errors:', error_count(target_test.values, predictions_test))


# In[19]:


def accuracy(answers, predictions):
    correct = 0
    for i in range(len(answers)):
        if answers[i] == predictions[i]:
            correct += 1
    return correct, correct / len(answers)

print('Accuracy:', accuracy(target_test.values, predictions_test))


# 
# <div class="alert alert-block alert-success"> 
# <b>CCOMENTARIO GENERAL  #1</b> <a class="tocSkip"></a>
# 
# Felicidades Oscar! Tu trabajo es excelente 
# 
# Has completado todos los items necesarios para aprobar la entrega.
# 
# </div>

# Comentarios Paso 5. 
# 
# Se presenta la aplicación del modelo de regresión logística con las métricas correspondientes para validar el nivel de exactitud requerido.
