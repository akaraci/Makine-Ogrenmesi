"""Örnek 1: Wine veri kümesinde KNN + GridSearchCV (sızıntısız Pipeline)."""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
pipe = Pipeline([
    ("scale", StandardScaler()),
    ("knn", KNeighborsClassifier())
])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(
    pipe,
    param_grid={
        "knn__n_neighbors": [1, 3, 5, 7, 11, 15],
        "knn__weights": ["uniform", "distance"],
        "knn__p": [1, 2],
    },
    scoring="f1_macro", cv=cv, n_jobs=-1, refit=True,
    return_train_score=True,
)
search.fit(X_train, y_train)
baseline = Pipeline([("scale", StandardScaler()),
                     ("knn", KNeighborsClassifier(n_neighbors=5))])
baseline.fit(X_train, y_train)
y_base = baseline.predict(X_test)
y_pred = search.predict(X_test)
print("Baseline test F1-macro:", round(f1_score(y_test, y_base, average="macro"), 4))
print("En iyi CV F1-macro:", round(search.best_score_, 4))
print("En iyi hiperparametreler:", search.best_params_)
print("Test F1-macro:", round(f1_score(y_test, y_pred, average="macro"), 4))
print("Test accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Aday sayısı:", len(search.cv_results_["params"]))
print(classification_report(y_test, y_pred, zero_division=0))
