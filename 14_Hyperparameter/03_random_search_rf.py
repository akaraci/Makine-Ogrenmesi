"""Örnek 3: Dengesiz örnek veri üzerinde RandomForest + RandomizedSearchCV."""
from scipy.stats import randint
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     RandomizedSearchCV)

X, y = make_classification(
    n_samples=1200, n_features=20, n_informative=7,
    n_redundant=3, weights=[0.86, 0.14], flip_y=0.04,
    class_sep=0.9, random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
model = RandomForestClassifier(random_state=42, n_jobs=1, class_weight="balanced")
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
search = RandomizedSearchCV(
    model,
    param_distributions={
        "n_estimators": randint(80, 201),
        "max_depth": [4, 6, 10, None],
        "min_samples_leaf": randint(1, 9),
        "max_features": ["sqrt", None],
    },
    n_iter=12, scoring="f1", cv=cv,
    random_state=42, n_jobs=-1, refit=True,
)
base = RandomForestClassifier(random_state=42, class_weight="balanced")
base.fit(X_train, y_train)
search.fit(X_train, y_train)
print("Olumlu sınıf oranı:", round(float(y.mean()), 3))
print("Baseline F1:", round(f1_score(y_test, base.predict(X_test)), 4))
print("En iyi CV F1:", round(search.best_score_, 4))
print("En iyi ayarlar:", search.best_params_)
print("Test F1:", round(f1_score(y_test, search.predict(X_test)), 4))
print("Test dengeli doğruluk:", round(balanced_accuracy_score(y_test, search.predict(X_test)), 4))
