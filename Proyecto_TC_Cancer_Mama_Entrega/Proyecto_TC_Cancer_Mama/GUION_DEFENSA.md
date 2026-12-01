# Guion sugerido para defensa oral (15 minutos)

- **0:00–1:30 | Introducción:** presentar problema, motivación y objetivo.
- **1:30–3:00 | Datos:** explicar origen del dataset, variables, clases y partición.
- **3:00–6:00 | Módulo 1:** justificar Random Forest y SVM; explicar validación cruzada y métricas.
- **6:00–8:30 | Módulo 2:** explicar entradas difusas, funciones de pertenencia, reglas y salida.
- **8:30–11:00 | Módulo 3:** explicar cromosoma, fitness, torneo, cruce, mutación y elitismo.
- **11:00–13:00 | Resultados:** comparar métricas, matriz de confusión y efecto de selección de variables.
- **13:00–14:15 | Integración y ética:** explicar el flujo completo y las limitaciones.
- **14:15–15:00 | Conclusiones:** responder por qué Accuracy sola es insuficiente.

## Preguntas probables del tribunal

1. **¿Por qué no basta Accuracy?** Porque no diferencia falsos positivos y falsos negativos, puede ocultar el rendimiento sobre la clase minoritaria y no representa calibración ni incertidumbre.
2. **¿Por qué F1?** Combina Precision y Recall mediante media armónica; resulta útil cuando ambas importan. En el dominio elegido debe analizarse también Recall por el coste potencial de falsos negativos.
3. **¿Qué aporta la lógica difusa?** Traduce entradas numéricas a conceptos lingüísticos y reglas interpretables, modelando transiciones graduales en vez de umbrales rígidos.
4. **¿Qué optimiza el algoritmo genético?** Un subconjunto de variables que maximiza el F1 de validación con una penalización suave por complejidad.
5. **¿Cómo se evita fuga de información?** La selección genética y el ajuste se realizan solo con entrenamiento; imputación y escalado están dentro de pipelines evaluados en cada pliegue.
6. **¿Puede utilizarse clínicamente?** No. Requiere validación externa y prospectiva, calibración, evaluación de sesgos, supervisión médica y aprobación regulatoria.

## Recomendación para el equipo
Cada integrante debe poder explicar los tres módulos, ejecutar el código en directo y justificar las métricas. Sustituyan los marcadores de autores/grupo y actualicen las tablas con el `results/metrics.json` producido en su propio entorno.
