# Sistema Inteligente de Soporte a la Decisión para Evaluación de Riesgo de Cáncer de Mama

## Objetivo
Integrar tres áreas de IA: aprendizaje automático supervisado, representación de conocimiento con incertidumbre mediante lógica difusa Mamdani y optimización por algoritmo genético.

## Dataset
Se utiliza `Breast Cancer Wisconsin (Diagnostic)` incluido en `scikit-learn` (`load_breast_cancer`). Contiene 569 instancias, 30 características numéricas derivadas de imágenes de aspiración con aguja fina y dos clases. En el proyecto se recodifica la clase positiva como **maligno** para facilitar la interpretación de sensibilidad/recall.

## Requisitos
Python 3.10 o superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución
Desde la carpeta raíz:

```bash
python src/train.py
streamlit run app.py
```

El entrenamiento realiza:
1. Separación estratificada 80/20 con semilla 42.
2. Comparación de Random Forest y SVM mediante validación cruzada estratificada de 5 pliegues.
3. Optimización de selección de características con algoritmo genético sobre el conjunto de entrenamiento.
4. Evaluación final en el conjunto de prueba y guardado de métricas/modelo.

Los resultados se guardan en `results/` y el modelo en `models/`.

## Arquitectura
- `src/train.py`: pipeline, comparación y evaluación.
- `src/genetic_selection.py`: cromosomas binarios, torneo, cruce de un punto, mutación y elitismo.
- `src/fuzzy_system.py`: inferencia difusa Mamdani con agregación max y centroide.
- `app.py`: interfaz Streamlit que integra la predicción y recomendación difusa.

## Consideraciones metodológicas
- La clase positiva es malignidad.
- Se reportan Accuracy, Precision, Recall, F1 y ROC-AUC; en un contexto de cribado, Recall y falsos negativos requieren atención especial.
- La incertidumbre difusa usada en la demo se aproxima mediante `1 - 2*abs(p-0.5)`. No es una estimación clínica ni una calibración formal.
- El algoritmo genético se ejecuta solo con entrenamiento para evitar fuga de información.
- Los datos son de dominio público y agregados; no contienen identificadores personales directos.

## Limitaciones y uso responsable
Este prototipo es exclusivamente académico. No debe emplearse para diagnóstico, tratamiento ni decisiones clínicas reales. El conjunto de datos no representa toda la diversidad poblacional ni todos los equipos/protocolos de adquisición. Antes de cualquier uso clínico serían necesarios validación externa, evaluación de sesgos, calibración, supervisión médica, gestión de riesgos y aprobación regulatoria.

## Uso de IA generativa
De acuerdo con las orientaciones docentes, el equipo debe declarar las herramientas de IA utilizadas y su propósito. Este proyecto se ha preparado con asistencia de ChatGPT para estructuración, apoyo de programación y redacción inicial. El equipo debe revisar, ejecutar, comprender, adaptar y asumir la responsabilidad de todo el contenido antes de entregarlo.

## Reproducibilidad
Semillas aleatorias fijadas en 42. Las métricas se generan al ejecutar el script; no se deben sustituir por resultados no reproducidos localmente.
