import random
import string
from typing import List

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification
from sklearn.cluster import KMeans

from models import (
    GeneticoRequest, GeneticoResponse,
    ArbolDecisionRequest, ArbolDecisionResponse, PacienteEvaluado,
    ClusterRequest, ClusterResponse
)


# ---------------- ALGORITMO GENÉTICO ----------------
def ejecutar_genetico(datos: GeneticoRequest) -> GeneticoResponse:
    objetivo = datos.mensaje_oculto
    alfabeto = string.ascii_letters + string.digits + string.punctuation + " "

    random.seed()
    longitud = len(objetivo)

    def crear_individuo():
        return "".join(random.choice(alfabeto) for _ in range(longitud))

    def aptitud(individuo):
        return sum(a == b for a, b in zip(individuo, objetivo))

    poblacion = [crear_individuo() for _ in range(datos.tam_poblacion)]
    mejor = max(poblacion, key=aptitud)
    historial = [aptitud(mejor)]
    generaciones = 0

    for generacion in range(1, datos.max_generaciones + 1):
        generaciones = generacion
        poblacion.sort(key=aptitud, reverse=True)
        mejor = poblacion[0]
        mejor_aptitud = aptitud(mejor)
        historial.append(mejor_aptitud)

        if mejor == objetivo:
            break

        # Elitismo: conservar el mejor individuo.
        nueva_poblacion = [mejor]

        while len(nueva_poblacion) < datos.tam_poblacion:
            padre1 = random.choice(poblacion[:max(2, datos.tam_poblacion // 2)])
            padre2 = random.choice(poblacion[:max(2, datos.tam_poblacion // 2)])

            if random.random() < datos.prob_cruce and longitud > 1:
                punto = random.randint(1, longitud - 1)
                hijo = padre1[:punto] + padre2[punto:]
            else:
                hijo = padre1

            caracteres = list(hijo)
            for i in range(longitud):
                if random.random() < datos.prob_mutacion:
                    caracteres[i] = random.choice(alfabeto)

            nueva_poblacion.append("".join(caracteres))

        poblacion = nueva_poblacion

    mejor = max(poblacion, key=aptitud)
    if aptitud(mejor) > historial[-1]:
        historial.append(aptitud(mejor))

    convergio = mejor == objetivo
    return GeneticoResponse(
        estado="exitoso" if convergio else "limite_generaciones",
        mensaje_oculto_objetivo=objetivo,
        solucion_obtenida=mejor,
        aptitud_alcanzada=aptitud(mejor),
        generaciones_ejecutadas=generaciones,
        convergencia=convergio,
        historial_fitness_max=historial
    )


# ---------------- ÁRBOL DE DECISIÓN ----------------
# Dataset sintético reproducible para fines académicos.
# No representa datos clínicos reales ni sirve para diagnóstico médico.
def _entrenar_arbol():
    X, y = make_classification(
        n_samples=1600,
        n_features=5,
        n_informative=5,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        weights=[0.55, 0.45],
        class_sep=0.9,
        random_state=42
    )

    # Llevar las características sintéticas a rangos semejantes a los del ejercicio.
    rangos = np.array([
        [18, 100],
        [80, 220],
        [100, 500],
        [60, 220],
        [0, 1]
    ], dtype=float)
    X_escalado = np.empty_like(X)
    for columna in range(5):
        minimo, maximo = X[:, columna].min(), X[:, columna].max()
        X_escalado[:, columna] = (
            (X[:, columna] - minimo) / (maximo - minimo) *
            (rangos[columna, 1] - rangos[columna, 0]) + rangos[columna, 0]
        )

    X_escalado[:, 0] = np.rint(X_escalado[:, 0])
    X_escalado[:, 1] = np.rint(X_escalado[:, 1])
    X_escalado[:, 2] = np.rint(X_escalado[:, 2])
    X_escalado[:, 3] = np.rint(X_escalado[:, 3])
    X_escalado[:, 4] = (X_escalado[:, 4] >= 0.5).astype(int)

    modelo = DecisionTreeClassifier(max_depth=5, random_state=42)
    modelo.fit(X_escalado, y)
    return modelo


_MODELO_ARBOl = _entrenar_arbol()


def evaluar_riesgo_cardiaco(datos: ArbolDecisionRequest) -> ArbolDecisionResponse:
    valores = [[
        datos.edad,
        datos.presion_sistolica,
        datos.colesterol,
        datos.frecuencia_max,
        datos.angina_ejercicio
    ]]
    clase = int(_MODELO_ARBOl.predict(valores)[0])
    probabilidades = _MODELO_ARBOl.predict_proba(valores)[0]
    indice_riesgo = list(_MODELO_ARBOl.classes_).index(1)
    probabilidad = float(probabilidades[indice_riesgo])

    if probabilidad >= 0.70:
        nivel = "Alto"
    elif probabilidad >= 0.40:
        nivel = "Moderado"
    else:
        nivel = "Bajo"

    diagnostico = (
        "Riesgo de Afección Cardiaca Detectado"
        if clase == 1 else
        "No se detecta riesgo elevado según el modelo"
    )

    return ArbolDecisionResponse(
        estado="exitoso",
        paciente_evaluado=PacienteEvaluado(**datos.model_dump()),
        clase_predicha=clase,
        diagnostico_texto=diagnostico,
        probabilidad_riesgo=round(probabilidad, 4),
        nivel_riesgo=nivel
    )


# ---------------- K-MEANS ----------------
def ejecutar_kmeans(datos: ClusterRequest) -> ClusterResponse:
    matriz = np.asarray(datos.datos, dtype=float)

    modelo = KMeans(
        n_clusters=datos.k_clusters,
        max_iter=datos.max_iteraciones,
        n_init=10,
        random_state=42
    )
    etiquetas = modelo.fit_predict(matriz)

    return ClusterResponse(
        estado="exitoso",
        k_utilizado=datos.k_clusters,
        num_muestras=int(matriz.shape[0]),
        centroides_finales=np.round(modelo.cluster_centers_, 4).tolist(),
        etiquetas_asignadas=etiquetas.astype(int).tolist(),
        inercia_wcss=round(float(modelo.inertia_), 4)
    )
