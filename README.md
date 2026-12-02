# API RESTful de Inteligencia Artificial con FastAPI

Proyecto académico con tres endpoints POST independientes:

- `POST /genetico`: reconstrucción de un mensaje mediante algoritmo genético.
- `POST /arbol_decision`: clasificación binaria con un Árbol de Decisión.
- `POST /cluster`: agrupamiento no supervisado mediante K-Means.

## Requisitos

- Python 3.10 o superior.
- pip.

## Instalación en Windows (PowerShell)

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si PowerShell bloquea la activación del entorno, ejecutar:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## Ejecución

Desde la carpeta que contiene `main.py`:

```powershell
uvicorn main:app --reload
```

Abrir Swagger UI:

`http://127.0.0.1:8000/docs`

## Pruebas de los endpoints

### 1. Algoritmo genético

```json
{
  "mensaje_oculto": "IA",
  "tam_poblacion": 100,
  "max_generaciones": 300,
  "prob_cruce": 0.8,
  "prob_mutacion": 0.05
}
```

### 2. Árbol de decisión

```json
{
  "edad": 55,
  "presion_sistolica": 145,
  "colesterol": 240,
  "frecuencia_max": 130,
  "angina_ejercicio": 1
}
```

### 3. K-Means

```json
{
  "k_clusters": 3,
  "max_iteraciones": 100,
  "datos": [
    [25.4, 60.1],
    [80.2, 15.3],
    [55.0, 48.9],
    [26.0, 61.0],
    [81.0, 14.0]
  ]
}
```

## Documentación de la API

FastAPI genera la documentación automáticamente a partir de los modelos Pydantic:

| URL | Descripción |
|---|---|
| `http://127.0.0.1:8000/docs` | Swagger UI (permite probar los endpoints con "Try it out") |
| `http://127.0.0.1:8000/redoc` | ReDoc (documentación de lectura) |
| `http://127.0.0.1:8000/openapi.json` | Esquema OpenAPI en JSON |

### Referencia de endpoints

#### `POST /genetico`

| Campo | Tipo | Restricción |
|---|---|---|
| `mensaje_oculto` | string | 1 a 100 caracteres imprimibles |
| `tam_poblacion` | int | > 10 y ≤ 500 |
| `max_generaciones` | int | > 1 y ≤ 1000 |
| `prob_cruce` | float | 0.0 a 1.0 |
| `prob_mutacion` | float | 0.0 a 0.5 |

Respuesta: `estado` (`exitoso` | `limite_generaciones`), `mensaje_oculto_objetivo`,
`solucion_obtenida`, `aptitud_alcanzada`, `generaciones_ejecutadas`, `convergencia`,
`historial_fitness_max`.

#### `POST /arbol_decision`

| Campo | Tipo | Restricción |
|---|---|---|
| `edad` | int | 18 a 100 |
| `presion_sistolica` | int | 80 a 220 |
| `colesterol` | int | 100 a 500 |
| `frecuencia_max` | int | 60 a 220 |
| `angina_ejercicio` | int | 0 o 1 |

Respuesta: `estado`, `paciente_evaluado`, `clase_predicha` (0/1), `diagnostico_texto`,
`probabilidad_riesgo` y `nivel_riesgo` (`Bajo` < 0.40, `Moderado` 0.40 a 0.69, `Alto` ≥ 0.70).

#### `POST /cluster`

| Campo | Tipo | Restricción |
|---|---|---|
| `k_clusters` | int | 2 a 10, y ≤ número de muestras |
| `max_iteraciones` | int | > 5 y ≤ 500 |
| `datos` | matriz de floats | mínimo 2 filas, rectangular, sin NaN ni infinitos |

Respuesta: `estado`, `k_utilizado`, `num_muestras`, `centroides_finales`,
`etiquetas_asignadas`, `inercia_wcss`.

### Códigos de respuesta

| Código | Cuándo ocurre |
|---|---|
| 200 | Solicitud válida |
| 404 | Ruta inexistente |
| 405 | Método distinto de POST en un endpoint de algoritmo |
| 422 | Cuerpo vacío, JSON malformado, campo faltante o extra, tipo o rango inválido |

## Pruebas automatizadas

El archivo `test_api.py` contiene 68 pruebas con `pytest` y `TestClient` de FastAPI
(no requiere levantar el servidor):

- **Documentación:** `/`, `/docs`, `/redoc` y `/openapi.json` (título, versión, los tres POST y `extra="forbid"`).
- **Cada POST:** respuesta válida con los ejemplos de este README, coherencia de los resultados
  (nivel de riesgo vs. probabilidad, historial de aptitud no decreciente, puntos cercanos en el mismo
  clúster), determinismo, valores en los límites permitidos.
- **Validación:** valores fuera de rango, tipos incorrectos, campos faltantes o adicionales,
  matriz no rectangular, `k_clusters` mayor que las muestras, mensaje no imprimible (todos devuelven 422).
- **HTTP general:** GET (405), cuerpo vacío o JSON malformado (422), ruta inexistente (404).

Instalar las dependencias de prueba y ejecutar:

```powershell
pip install pytest httpx
pytest -v
```

## Arquitectura

```text
proyecto_final_ia/
├── main.py
├── models.py
├── services.py
├── test_api.py
├── requirements.txt
└── README.md
```

Todos los endpoints se declaran exclusivamente en `main.py`.
Los modelos de entrada y salida Pydantic están concentrados en `models.py`.
La lógica de los algoritmos se encuentra en `services.py`.

## Validación

Pydantic valida los tipos, límites y estructura de los datos. Los campos adicionales
se rechazan (`extra="forbid"`). FastAPI responde con HTTP 422 cuando el cuerpo
no cumple el esquema.

## Nota académica importante sobre el árbol de decisión

El enunciado no proporciona un conjunto de datos clínicos ni un modelo entrenado.
Por eso, esta implementación entrena un árbol con datos sintéticos reproducibles
generados con Scikit-Learn. Sirve para demostrar el flujo técnico de entrenamiento
e inferencia, pero **no es un modelo clínico validado y no debe utilizarse para
diagnosticar ni tomar decisiones médicas**. Para resultados clínicos reales se
necesita un conjunto de datos autorizado, documentado y validado.

## Respuestas

Los tres endpoints devuelven objetos JSON. La documentación interactiva se encuentra
en `/docs`.
