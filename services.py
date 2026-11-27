import random
import string
import numpy as np
from fastapi import HTTPException
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from models import GeneticoRequest, ArbolDecisionRequest, ClusterRequest


# ==========================================
# 1. ALGORITMO GENÉTICO (Mensaje Oculto)
# ==========================================
def ejecutar_genetico(req: GeneticoRequest) -> dict:
    objetivo = req.mensaje_oculto
    longitud = len(objetivo)
    caracteres = list(set(string.ascii_letters + string.digits + " áéíóúÁÉÍÓÚñÑ.,!?" + objetivo))

    def calcular_aptitud(individuo: str) -> int:
        return sum(1 for a, b in zip(individuo, objetivo) if a == b)

    poblacion = [
        "".join(random.choice(caracteres) for _ in range(longitud))
        for _ in range(req.tam_poblacion)
    ]

    historial_fitness = []
    mejor_individuo = ""
    mejor_aptitud = -1
    generaciones_ejecutadas = 0
    convergencia = False

    for gen in range(1, req.max_generaciones + 1):
        generaciones_ejecutadas = gen
        evaluados = [(ind, calcular_aptitud(ind)) for ind in poblacion]
        evaluados.sort(key=lambda x: x[1], reverse=True)

        actual_mejor, actual_aptitud = evaluados[0]
        if actual_aptitud > mejor_aptitud:
            mejor_individuo = actual_mejor
            mejor_aptitud = actual_aptitud

        historial_fitness.append(mejor_aptitud)

        if mejor_aptitud == longitud:
            convergencia = True
            break

        # Elitismo: conservar los 2 mejores individuos
        nueva_poblacion = [evaluados[0][0], evaluados[1][0]]

        while len(nueva_poblacion) < req.tam_poblacion:
            padre1 = max(random.sample(evaluados, k=3), key=lambda x: x[1])[0]
            padre2 = max(random.sample(evaluados, k=3), key=lambda x: x[1])[0]

            if random.random() < req.prob_cruce and longitud > 1:
                punto = random.randint(1, longitud - 1)
                hijo = padre1[:punto] + padre2[punto:]
            else:
                hijo = padre1

            hijo_lista = list(hijo)
            for i in range(longitud):
                if random.random() < req.prob_mutacion:
                    hijo_lista[i] = random.choice(caracteres)

            nueva_poblacion.append("".join(hijo_lista))

        poblacion = nueva_poblacion

    return {
        "estado": "exitoso",
        "mensaje_oculto_objetivo": objetivo,
        "solucion_obtenida": mejor_individuo,
        "aptitud_alcanzada": mejor_aptitud,
        "generaciones_ejecutadas": generaciones_ejecutadas,
        "convergencia": convergencia,
        "historial_fitness_max": historial_fitness,
    }


# ==========================================
# 2. ÁRBOL DE DECISIÓN (Riesgo Cardiaco)
# ==========================================
def _entrenar_modelo_cardiaco() -> DecisionTreeClassifier:
    rng = np.random.default_rng(42)
    n_muestras = 400

    edad = rng.integers(18, 90, size=n_muestras)
    presion = rng.integers(90, 200, size=n_muestras)
    colesterol = rng.integers(120, 400, size=n_muestras)
    frec_max = rng.integers(70, 200, size=n_muestras)
    angina = rng.integers(0, 2, size=n_muestras)

    puntaje_riesgo = (
        (edad > 50).astype(int) * 1.5
        + (presion > 140).astype(int) * 2.0
        + (colesterol > 240).astype(int) * 1.5
        + (frec_max < 130).astype(int) * 1.0
        + angina * 2.5
        + rng.normal(0, 0.8, size=n_muestras)
    )
    y = (puntaje_riesgo >= 3.5).astype(int)
    X = np.column_stack([edad, presion, colesterol, frec_max, angina])

    modelo = DecisionTreeClassifier(max_depth=5, random_state=42)
    modelo.fit(X, y)
    return modelo


MODELO_ARBOL = _entrenar_modelo_cardiaco()


def predecir_riesgo_cardiaco(req: ArbolDecisionRequest) -> dict:
    caracteristicas = np.array([[
        req.edad,
        req.presion_sistolica,
        req.colesterol,
        req.frecuencia_max,
        req.angina_ejercicio,
    ]])

    clase = int(MODELO_ARBOL.predict(caracteristicas)[0])
    probabilidades = MODELO_ARBOL.predict_proba(caracteristicas)[0]
    prob_riesgo = round(float(probabilidades[1]), 2)

    if clase == 1:
        diagnostico = "Riesgo de Afección Cardiaca Detectado"
    else:
        diagnostico = "Sin Riesgo de Afección Cardiaca Detectado"

    if prob_riesgo >= 0.70:
        nivel = "Alto"
    elif prob_riesgo >= 0.40:
        nivel = "Medio"
    else:
        nivel = "Bajo"

    return {
        "estado": "exitoso",
        "paciente_evaluado": req.model_dump(),
        "clase_predicha": clase,
        "diagnostico_texto": diagnostico,
        "probabilidad_riesgo": prob_riesgo,
        "nivel_riesgo": nivel,
    }


# ==========================================
# 3. CLUSTERING K-MEANS
# ==========================================
def ejecutar_kmeans(req: ClusterRequest) -> dict:
    if len(req.datos) < req.k_clusters:
        raise HTTPException(
            status_code=422,
            detail=f"El número de muestras ({len(req.datos)}) debe ser mayor o igual a k_clusters ({req.k_clusters})."
        )

    longitudes = {len(fila) for fila in req.datos}
    if len(longitudes) != 1 or 0 in longitudes:
        raise HTTPException(
            status_code=422,
            detail="Todas las filas en 'datos' deben tener la misma cantidad de dimensiones y no estar vacías."
        )

    matriz = np.array(req.datos, dtype=float)
    kmeans = KMeans(
        n_clusters=req.k_clusters,
        max_iter=req.max_iteraciones,
        random_state=42,
        n_init="auto"
    )
    kmeans.fit(matriz)

    centroides = [[round(val, 2) for val in centroide] for centroide in kmeans.cluster_centers_.tolist()]
    etiquetas = [int(e) for e in kmeans.labels_.tolist()]
    inercia = round(float(kmeans.inertia_), 2)

    return {
        "estado": "exitoso",
        "k_utilizado": req.k_clusters,
        "num_muestras": len(req.datos),
        "centroides_finales": centroides,
        "etiquetas_asignadas": etiquetas,
        "inercia_wcss": inercia,
    }