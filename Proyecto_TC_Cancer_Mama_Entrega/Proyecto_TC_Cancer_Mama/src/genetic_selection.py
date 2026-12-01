"""Algoritmo genético binario para selección de características."""
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def genetic_feature_selection(X, y, population_size=12, generations=8,
                               mutation_rate=0.05, random_state=42):
    rng = np.random.default_rng(random_state)
    n_features = X.shape[1]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cache = {}

    def fitness(mask):
        key = tuple(mask.astype(int))
        if key in cache:
            return cache[key]
        if mask.sum() == 0:
            return 0.0
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svc", SVC(C=1.0, kernel="rbf", class_weight="balanced"))
        ])
        score = cross_val_score(model, X.iloc[:, mask], y, cv=cv,
                                scoring="f1", n_jobs=-1).mean()
        # Desempate suave a favor de subconjuntos compactos.
        score -= 0.002 * (mask.sum() / n_features)
        cache[key] = float(score)
        return float(score)

    population = [rng.integers(0, 2, n_features).astype(bool)
                  for _ in range(population_size)]
    for chromosome in population:
        if chromosome.sum() < 2:
            chromosome[:2] = True

    history = []
    best_mask, best_score = None, -1.0

    for generation in range(generations):
        scores = np.array([fitness(ch) for ch in population])
        order = np.argsort(scores)[::-1]
        if scores[order[0]] > best_score:
            best_score = float(scores[order[0]])
            best_mask = population[order[0]].copy()
        history.append({"generation": generation + 1,
                        "best_fitness": best_score,
                        "selected_features": int(best_mask.sum())})

        next_population = [population[order[0]].copy(),
                           population[order[1]].copy()]
        while len(next_population) < population_size:
            def tournament():
                ids = rng.choice(len(population), 3, replace=False)
                winner = ids[np.argmax(scores[ids])]
                return population[winner]
            p1, p2 = tournament(), tournament()
            cut = rng.integers(1, n_features)
            child = np.concatenate([p1[:cut], p2[cut:]]).copy()
            mutation = rng.random(n_features) < mutation_rate
            child[mutation] = ~child[mutation]
            if child.sum() < 2:
                child[:2] = True
            next_population.append(child)
        population = next_population

    return best_mask, history, best_score
