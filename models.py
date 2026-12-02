from typing import List, Literal
from pydantic import BaseModel, Field, ConfigDict, FiniteFloat, field_validator, model_validator


class ModeloBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GeneticoRequest(ModeloBase):
    mensaje_oculto: str = Field(min_length=1, max_length=100)
    tam_poblacion: int = Field(gt=10, le=500)
    max_generaciones: int = Field(gt=1, le=1000)
    prob_cruce: FiniteFloat = Field(ge=0.0, le=1.0)
    prob_mutacion: FiniteFloat = Field(ge=0.0, le=0.5)

    @field_validator("mensaje_oculto")
    @classmethod
    def validar_mensaje(cls, valor: str) -> str:
        if not valor.isprintable():
            raise ValueError("El mensaje debe contener únicamente caracteres imprimibles.")
        return valor


class GeneticoResponse(ModeloBase):
    estado: Literal["exitoso", "limite_generaciones"]
    mensaje_oculto_objetivo: str
    solucion_obtenida: str
    aptitud_alcanzada: int
    generaciones_ejecutadas: int
    convergencia: bool
    historial_fitness_max: List[int]


class ArbolDecisionRequest(ModeloBase):
    edad: int = Field(ge=18, le=100)
    presion_sistolica: int = Field(ge=80, le=220)
    colesterol: int = Field(ge=100, le=500)
    frecuencia_max: int = Field(ge=60, le=220)
    angina_ejercicio: int = Field(ge=0, le=1)


class PacienteEvaluado(ModeloBase):
    edad: int
    presion_sistolica: int
    colesterol: int
    frecuencia_max: int
    angina_ejercicio: int


class ArbolDecisionResponse(ModeloBase):
    estado: Literal["exitoso"]
    paciente_evaluado: PacienteEvaluado
    clase_predicha: int
    diagnostico_texto: str
    probabilidad_riesgo: float
    nivel_riesgo: Literal["Bajo", "Moderado", "Alto"]


class ClusterRequest(ModeloBase):
    k_clusters: int = Field(ge=2, le=10)
    max_iteraciones: int = Field(gt=5, le=500)
    datos: List[List[FiniteFloat]] = Field(min_length=2)

    @model_validator(mode="after")
    def validar_matriz(self):
        dimensiones = len(self.datos[0])
        if dimensiones == 0:
            raise ValueError("Cada muestra debe contener al menos una característica.")
        if len(self.datos) < self.k_clusters:
            raise ValueError("La cantidad de muestras debe ser mayor o igual a k_clusters.")
        if any(len(fila) != dimensiones for fila in self.datos):
            raise ValueError("La matriz debe ser rectangular: todas las filas deben tener igual dimensión.")
        return self


class ClusterResponse(ModeloBase):
    estado: Literal["exitoso"]
    k_utilizado: int
    num_muestras: int
    centroides_finales: List[List[float]]
    etiquetas_asignadas: List[int]
    inercia_wcss: float
