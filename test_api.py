"""Pruebas de los endpoints POST y de la documentación de la API.

Ejecutar desde la carpeta del proyecto:
    pytest -v
"""
import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


# ---------------- Datos válidos (los mismos del README) ----------------
GENETICO_OK = {
    "mensaje_oculto": "IA",
    "tam_poblacion": 100,
    "max_generaciones": 300,
    "prob_cruce": 0.8,
    "prob_mutacion": 0.05,
}

ARBOL_OK = {
    "edad": 55,
    "presion_sistolica": 145,
    "colesterol": 240,
    "frecuencia_max": 130,
    "angina_ejercicio": 1,
}

CLUSTER_OK = {
    "k_clusters": 3,
    "max_iteraciones": 100,
    "datos": [[25.4, 60.1], [80.2, 15.3], [55.0, 48.9], [26.0, 61.0], [81.0, 14.0]],
}


def con(base: dict, **cambios) -> dict:
    """Copia de `base` con campos modificados."""
    return {**base, **cambios}


# ---------------- Raíz y documentación ----------------
class TestDocumentacion:
    def test_inicio(self):
        r = client.get("/")
        assert r.status_code == 200
        cuerpo = r.json()
        assert cuerpo["estado"] == "exitoso"
        assert set(cuerpo["endpoints"]) == {"/genetico", "/arbol_decision", "/cluster"}
        assert cuerpo["documentacion"] == "/docs"

    def test_swagger_ui_disponible(self):
        r = client.get("/docs")
        assert r.status_code == 200
        assert "swagger" in r.text.lower()

    def test_redoc_disponible(self):
        assert client.get("/redoc").status_code == 200

    def test_openapi_metadatos(self):
        esquema = client.get("/openapi.json").json()
        assert esquema["info"]["title"] == "API RESTful de Inteligencia Artificial"
        assert esquema["info"]["version"] == "1.0.0"

    def test_openapi_declara_los_tres_post(self):
        rutas = client.get("/openapi.json").json()["paths"]
        for ruta in ("/genetico", "/arbol_decision", "/cluster"):
            assert "post" in rutas[ruta]

    def test_openapi_rechaza_campos_extra(self):
        esquemas = client.get("/openapi.json").json()["components"]["schemas"]
        for nombre in ("GeneticoRequest", "ArbolDecisionRequest", "ClusterRequest"):
            assert esquemas[nombre]["additionalProperties"] is False


# ---------------- POST /genetico ----------------
class TestGenetico:
    def test_respuesta_exitosa(self):
        r = client.post("/genetico", json=GENETICO_OK)
        assert r.status_code == 200
        c = r.json()
        assert c["mensaje_oculto_objetivo"] == "IA"
        assert len(c["solucion_obtenida"]) == 2
        assert c["estado"] in ("exitoso", "limite_generaciones")
        assert c["convergencia"] == (c["solucion_obtenida"] == "IA")
        assert c["aptitud_alcanzada"] == sum(a == b for a, b in zip(c["solucion_obtenida"], "IA"))
        assert 1 <= c["generaciones_ejecutadas"] <= 300
        assert len(c["historial_fitness_max"]) >= 1

    def test_converge_con_mensaje_corto(self):
        r = client.post("/genetico", json=con(GENETICO_OK, mensaje_oculto="A", max_generaciones=1000, tam_poblacion=200))
        c = r.json()
        assert c["convergencia"] is True
        assert c["estado"] == "exitoso"
        assert c["solucion_obtenida"] == "A"

    def test_limite_de_generaciones(self):
        datos = con(GENETICO_OK, mensaje_oculto="Mensaje largo imposible en 2 generaciones",
                    max_generaciones=2, prob_mutacion=0.0)
        c = client.post("/genetico", json=datos).json()
        assert c["estado"] == "limite_generaciones"
        assert c["convergencia"] is False
        assert c["generaciones_ejecutadas"] == 2

    def test_historial_no_decrece_por_elitismo(self):
        c = client.post("/genetico", json=GENETICO_OK).json()
        h = c["historial_fitness_max"]
        assert all(h[i] <= h[i + 1] for i in range(len(h) - 1))

    @pytest.mark.parametrize("campo,valor", [
        ("mensaje_oculto", ""),
        ("mensaje_oculto", "x" * 101),
        ("mensaje_oculto", "hola\nmundo"),   # no imprimible
        ("tam_poblacion", 10),               # gt=10
        ("tam_poblacion", 501),
        ("max_generaciones", 1),             # gt=1
        ("max_generaciones", 1001),
        ("prob_cruce", 1.1),
        ("prob_cruce", -0.1),
        ("prob_mutacion", 0.51),
        ("tam_poblacion", "cien"),
    ])
    def test_valores_invalidos_422(self, campo, valor):
        assert client.post("/genetico", json=con(GENETICO_OK, **{campo: valor})).status_code == 422

    def test_campo_faltante_422(self):
        datos = dict(GENETICO_OK)
        del datos["prob_cruce"]
        assert client.post("/genetico", json=datos).status_code == 422

    def test_campo_extra_422(self):
        assert client.post("/genetico", json=con(GENETICO_OK, extra=1)).status_code == 422

    def test_limites_validos(self):
        datos = con(GENETICO_OK, tam_poblacion=11, max_generaciones=2, prob_cruce=0.0, prob_mutacion=0.5)
        assert client.post("/genetico", json=datos).status_code == 200


# ---------------- POST /arbol_decision ----------------
class TestArbolDecision:
    def test_respuesta_exitosa(self):
        r = client.post("/arbol_decision", json=ARBOL_OK)
        assert r.status_code == 200
        c = r.json()
        assert c["estado"] == "exitoso"
        assert c["paciente_evaluado"] == ARBOL_OK
        assert c["clase_predicha"] in (0, 1)
        assert 0.0 <= c["probabilidad_riesgo"] <= 1.0
        assert c["nivel_riesgo"] in ("Bajo", "Moderado", "Alto")

    def test_coherencia_nivel_y_probabilidad(self):
        c = client.post("/arbol_decision", json=ARBOL_OK).json()
        p = c["probabilidad_riesgo"]
        esperado = "Alto" if p >= 0.70 else "Moderado" if p >= 0.40 else "Bajo"
        assert c["nivel_riesgo"] == esperado

    def test_coherencia_diagnostico_y_clase(self):
        c = client.post("/arbol_decision", json=ARBOL_OK).json()
        if c["clase_predicha"] == 1:
            assert "Riesgo" in c["diagnostico_texto"]
        else:
            assert "No se detecta" in c["diagnostico_texto"]

    def test_determinista(self):
        a = client.post("/arbol_decision", json=ARBOL_OK).json()
        b = client.post("/arbol_decision", json=ARBOL_OK).json()
        assert a == b

    @pytest.mark.parametrize("campo,valor", [
        ("edad", 17), ("edad", 101),
        ("presion_sistolica", 79), ("presion_sistolica", 221),
        ("colesterol", 99), ("colesterol", 501),
        ("frecuencia_max", 59), ("frecuencia_max", 221),
        ("angina_ejercicio", 2), ("angina_ejercicio", -1),
        ("edad", "cincuenta"),
    ])
    def test_valores_invalidos_422(self, campo, valor):
        assert client.post("/arbol_decision", json=con(ARBOL_OK, **{campo: valor})).status_code == 422

    def test_campo_faltante_422(self):
        datos = dict(ARBOL_OK)
        del datos["colesterol"]
        assert client.post("/arbol_decision", json=datos).status_code == 422

    def test_campo_extra_422(self):
        assert client.post("/arbol_decision", json=con(ARBOL_OK, sexo="M")).status_code == 422

    def test_limites_validos(self):
        minimos = {"edad": 18, "presion_sistolica": 80, "colesterol": 100, "frecuencia_max": 60, "angina_ejercicio": 0}
        maximos = {"edad": 100, "presion_sistolica": 220, "colesterol": 500, "frecuencia_max": 220, "angina_ejercicio": 1}
        assert client.post("/arbol_decision", json=minimos).status_code == 200
        assert client.post("/arbol_decision", json=maximos).status_code == 200


# ---------------- POST /cluster ----------------
class TestCluster:
    def test_respuesta_exitosa(self):
        r = client.post("/cluster", json=CLUSTER_OK)
        assert r.status_code == 200
        c = r.json()
        assert c["estado"] == "exitoso"
        assert c["k_utilizado"] == 3
        assert c["num_muestras"] == 5
        assert len(c["centroides_finales"]) == 3
        assert all(len(cen) == 2 for cen in c["centroides_finales"])
        assert len(c["etiquetas_asignadas"]) == 5
        assert set(c["etiquetas_asignadas"]) <= {0, 1, 2}
        assert c["inercia_wcss"] >= 0

    def test_agrupa_puntos_cercanos(self):
        e = client.post("/cluster", json=CLUSTER_OK).json()["etiquetas_asignadas"]
        assert e[0] == e[3]   # (25.4,60.1) y (26,61)
        assert e[1] == e[4]   # (80.2,15.3) y (81,14)
        assert e[0] != e[1]

    def test_inercia_cero_con_k_igual_a_muestras(self):
        datos = {"k_clusters": 2, "max_iteraciones": 10, "datos": [[0, 0], [10, 10]]}
        c = client.post("/cluster", json=datos).json()
        assert c["inercia_wcss"] == 0.0

    def test_una_dimension(self):
        datos = {"k_clusters": 2, "max_iteraciones": 10, "datos": [[1], [2], [100], [101]]}
        c = client.post("/cluster", json=datos).json()
        assert c["etiquetas_asignadas"][0] == c["etiquetas_asignadas"][1]
        assert c["etiquetas_asignadas"][2] == c["etiquetas_asignadas"][3]

    def test_determinista(self):
        assert client.post("/cluster", json=CLUSTER_OK).json() == client.post("/cluster", json=CLUSTER_OK).json()

    @pytest.mark.parametrize("cambios", [
        {"k_clusters": 1},
        {"k_clusters": 11},
        {"max_iteraciones": 5},                  # gt=5
        {"max_iteraciones": 501},
        {"k_clusters": 4, "datos": [[1, 1], [2, 2], [3, 3]]},   # menos muestras que k
        {"datos": [[1, 2]]},                      # min_length=2
        {"datos": [[1, 2], [3]]},                 # no rectangular
        {"datos": [[], []]},                      # sin características
        {"datos": [["a", "b"], ["c", "d"]]},
    ])
    def test_valores_invalidos_422(self, cambios):
        assert client.post("/cluster", json=con(CLUSTER_OK, **cambios)).status_code == 422

    def test_campo_faltante_422(self):
        datos = dict(CLUSTER_OK)
        del datos["datos"]
        assert client.post("/cluster", json=datos).status_code == 422

    def test_campo_extra_422(self):
        assert client.post("/cluster", json=con(CLUSTER_OK, extra=True)).status_code == 422


# ---------------- Comportamiento HTTP general ----------------
class TestHTTP:
    @pytest.mark.parametrize("ruta", ["/genetico", "/arbol_decision", "/cluster"])
    def test_get_no_permitido(self, ruta):
        assert client.get(ruta).status_code == 405

    @pytest.mark.parametrize("ruta", ["/genetico", "/arbol_decision", "/cluster"])
    def test_cuerpo_vacio_422(self, ruta):
        assert client.post(ruta).status_code == 422

    @pytest.mark.parametrize("ruta", ["/genetico", "/arbol_decision", "/cluster"])
    def test_json_malformado_422(self, ruta):
        r = client.post(ruta, content="{no es json", headers={"Content-Type": "application/json"})
        assert r.status_code == 422

    def test_ruta_inexistente_404(self):
        assert client.post("/no_existe", json={}).status_code == 404
