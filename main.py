from fastapi import FastAPI
from fastapi.responses import JSONResponse
from models import (
    GeneticoRequest, GeneticoResponse,
    ArbolDecisionRequest, ArbolDecisionResponse,
    ClusterRequest, ClusterResponse
)
from services import ejecutar_genetico, evaluar_riesgo_cardiaco, ejecutar_kmeans

app = FastAPI(
    title="API RESTful de Inteligencia Artificial",
    description="Tres algoritmos de IA: Algoritmo Genético, Árbol de Decisión y K-Means.",
    version="1.0.0"
)

@app.get("/")
def inicio():
    return {
        "estado": "exitoso",
        "mensaje": "API de Inteligencia Artificial en funcionamiento",
        "endpoints": ["/genetico", "/arbol_decision", "/cluster"],
        "documentacion": "/docs"
    }

@app.post("/genetico", response_model=GeneticoResponse)
def endpoint_genetico(datos: GeneticoRequest):
    resultado = ejecutar_genetico(datos)
    return JSONResponse(content=resultado.model_dump())

@app.post("/arbol_decision", response_model=ArbolDecisionResponse)
def endpoint_arbol_decision(datos: ArbolDecisionRequest):
    resultado = evaluar_riesgo_cardiaco(datos)
    return JSONResponse(content=resultado.model_dump())

@app.post("/cluster", response_model=ClusterResponse)
def endpoint_cluster(datos: ClusterRequest):
    resultado = ejecutar_kmeans(datos)
    return JSONResponse(content=resultado.model_dump())
