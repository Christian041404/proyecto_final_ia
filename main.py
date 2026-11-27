from fastapi import FastAPI
from models import (
    GeneticoRequest,
    GeneticoResponse,
    ArbolDecisionRequest,
    ArbolDecisionResponse,
    ClusterRequest,
    ClusterResponse,
)
import services

app = FastAPI(
    title="API RESTful de IA - Actividad Final",
    description="Backend en FastAPI con Algoritmo Genético, Árbol de Decisión y K-Means.",
    version="1.0.0",
)


@app.post("/genetico", response_model=GeneticoResponse)
def endpoint_genetico(req: GeneticoRequest):
    return services.ejecutar_genetico(req)


@app.post("/arbol_decision", response_model=ArbolDecisionResponse)
def endpoint_arbol(req: ArbolDecisionRequest):
    return services.predecir_riesgo_cardiaco(req)


@app.post("/cluster", response_model=ClusterResponse)
def endpoint_cluster(req: ClusterRequest):
    return services.ejecutar_kmeans(req)