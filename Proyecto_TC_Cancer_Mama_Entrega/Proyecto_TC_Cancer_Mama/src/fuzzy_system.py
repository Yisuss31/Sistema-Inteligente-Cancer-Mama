"""Sistema difuso Mamdani implementado con funciones de pertenencia triangulares."""
import numpy as np

def trimf(x, abc):
    a, b, c = abc
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    if b != a:
        idx = (a < x) & (x <= b)
        y[idx] = (x[idx] - a) / (b - a)
    else:
        y[x == a] = 1.0
    if c != b:
        idx = (b < x) & (x < c)
        y[idx] = (c - x[idx]) / (c - b)
    else:
        y[x == b] = 1.0
    y[x == b] = 1.0
    return np.clip(y, 0, 1)

def fuzzy_decision(malignancy_probability, uncertainty):
    """
    Entradas en [0,1]. La incertidumbre es máxima cuando p está cerca de 0.5.
    Salida: puntuación de prioridad de revisión entre 0 y 100.
    Es una regla académica ilustrativa, no un protocolo clínico.
    """
    p = float(np.clip(malignancy_probability, 0, 1))
    u = float(np.clip(uncertainty, 0, 1))
    universe = np.linspace(0, 100, 1001)

    p_low = float(trimf(np.array([p]), [0.0, 0.0, 0.55])[0])
    p_med = float(trimf(np.array([p]), [0.25, 0.5, 0.75])[0])
    p_high = float(trimf(np.array([p]), [0.45, 1.0, 1.0])[0])
    u_low = float(trimf(np.array([u]), [0.0, 0.0, 0.6])[0])
    u_high = float(trimf(np.array([u]), [0.3, 1.0, 1.0])[0])

    out_low = trimf(universe, [0, 0, 35])
    out_medium = trimf(universe, [20, 50, 80])
    out_high = trimf(universe, [60, 100, 100])

    # Reglas Mamdani: AND=min; agregación=max; defuzzificación centroide.
    rules = [
        (min(p_low, u_low), out_low),
        (min(p_low, u_high), out_medium),
        (min(p_med, u_low), out_medium),
        (min(p_med, u_high), out_high),
        (min(p_high, u_low), out_high),
        (min(p_high, u_high), out_high),
    ]
    aggregated = np.zeros_like(universe)
    for strength, consequent in rules:
        aggregated = np.maximum(aggregated, np.minimum(strength, consequent))
    denom = aggregated.sum()
    score = float((universe * aggregated).sum() / denom) if denom else 50.0

    if score < 35:
        label = "Prioridad baja"
        recommendation = "Revisión rutinaria según el contexto y criterio profesional."
    elif score < 65:
        label = "Prioridad intermedia"
        recommendation = "Revisar el caso y considerar información complementaria."
    else:
        label = "Prioridad alta"
        recommendation = "Revisión prioritaria por personal sanitario cualificado."

    return {"priority_score": round(score, 2), "priority": label,
            "recommendation": recommendation, "uncertainty": round(u, 4)}
