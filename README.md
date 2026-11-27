# API RESTful de Inteligencia Artificial con FastAPI

Actividad final de la asignatura **Fundamentos de Inteligencia Artificial** (División de Tecnologías de la Información). Este proyecto implementa un backend en Python con FastAPI bajo una arquitectura de punto de acceso único (`main.py`), validación estricta con Pydantic (`models.py`) y separación de lógica de negocio (`services.py`).

## Autor
* **Christian Alejandro Aguila Mastranzo**

## Endpoints Disponibles
1. **`POST /genetico`**: Reconstrucción de un mensaje oculto mediante un Algoritmo Genético (selección por torneo, elitismo, cruce y mutación).
2. **`POST /arbol_decision`**: Predicción clínica de riesgo de afección cardiaca utilizando un Árbol de Decisión (`scikit-learn`).
3. **`POST /cluster`**: Segmentación de matrices dinámicas de datos sin etiquetar mediante Clustering K-Means, retornando centroides, etiquetas e inercia WCSS.

## Estructura del Proyecto
```text
proyecto_final_ia/
├── main.py            # Punto de acceso único y declaración de los 3 endpoints
├── models.py          # Esquemas de validación Pydantic (Request / Response)
├── services.py        # Lógica de los algoritmos (AG, Árbol de Decisión, K-Means)
├── requirements.txt   # Dependencias del proyecto
└── README.md          # Documentación técnica y guía de ejecución
```

## Requisitos Previos
* Python 3.10 o superior

## Instalación y Ejecución

1. Clonar el repositorio y acceder al directorio:
   ```bash
   git clone https://github.com/Christian041404/proyecto_final_ia.git
   cd proyecto_final_ia
   ```

2. Crear y activar el entorno virtual:
   ```bash
   python -m venv venv
   # En Windows (PowerShell):
   .\venv\Scripts\activate
   # En macOS / Linux:
   source venv/bin/activate
   ```

3. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

4. Ejecutar el servidor de desarrollo con Uvicorn:
   ```bash
   uvicorn main:app --reload
   ```

5. Abrir la interfaz interactiva Swagger UI en el navegador:
   `http://localhost:8000/docs`

---

## Ejemplos de Consumo (Payloads JSON y cURL)

### 1. Algoritmo Genético (`POST /genetico`)
```bash
curl -X POST "[http://127.0.0.1:8000/genetico](http://127.0.0.1:8000/genetico)" \
  -H "Content-Type: application/json" \
  -d '{
    "mensaje_oculto": "IA EVOLUTIVA 2026",
    "tam_poblacion": 150,
    "max_generaciones": 500,
    "prob_cruce": 0.8,
    "prob_mutacion": 0.05
  }'
```

### 2. Árbol de Decisión (`POST /arbol_decision`)
```bash
curl -X POST "[http://127.0.0.1:8000/arbol_decision](http://127.0.0.1:8000/arbol_decision)" \
  -H "Content-Type: application/json" \
  -d '{
    "edad": 55,
    "presion_sistolica": 145,
    "colesterol": 240,
    "frecuencia_max": 130,
    "angina_ejercicio": 1
  }'
```

### 3. Clustering K-Means (`POST /cluster`)
```bash
curl -X POST "[http://127.0.0.1:8000/cluster](http://127.0.0.1:8000/cluster)" \
  -H "Content-Type: application/json" \
  -d '{
    "k_clusters": 3,
    "max_iteraciones": 100,
    "datos": [
      [25.0, 60.0],
      [54.0, 48.0],
      [80.0, 15.0],
      [26.0, 61.0],
      [56.0, 50.0]
    ]
  }'
```