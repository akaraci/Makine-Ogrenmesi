"""Örnek 4: Optuna (TPE) ile SVM parametre arama; test kümesi aramada kullanılmaz."""
import optuna
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score

X, y = make_moons(n_samples=400, noise=0.23, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.25, random_state=42
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def objective(trial):
    C = trial.suggest_float("C", 1e-2, 1e2, log=True)
    gamma = trial.suggest_float("gamma", 1e-3, 1e1, log=True)
    pipe = Pipeline([("scale", StandardScaler()),
                     ("svc", SVC(C=C, gamma=gamma, kernel="rbf"))])
    return cross_val_score(pipe, X_train, y_train,
                           scoring="f1", cv=cv, n_jobs=1).mean()

study = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=20, show_progress_bar=False)
model = Pipeline([("scale", StandardScaler()),
                  ("svc", SVC(kernel="rbf", **study.best_params))])
model.fit(X_train, y_train)
print("En iyi CV F1:", round(study.best_value, 4))
print("En iyi parametreler:", study.best_params)
print("Bağımsız test F1:", round(f1_score(y_test, model.predict(X_test)), 4))
