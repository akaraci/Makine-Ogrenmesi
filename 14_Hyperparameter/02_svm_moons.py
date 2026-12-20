"""Örnek 2: Make-moons ile SVM C ve gamma ayarı."""
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score

X, y = make_moons(n_samples=400, noise=0.23, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.25, random_state=42
)
pipe = Pipeline([("scale", StandardScaler()), ("svc", SVC(kernel="rbf"))])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(
    pipe, {"svc__C": [0.1, 1, 10, 100],
           "svc__gamma": [0.01, 0.1, 1, 10]},
    scoring="f1", cv=cv, n_jobs=-1,
)
search.fit(X_train, y_train)
print("En iyi C ve gamma:", search.best_params_)
print("CV F1:", round(search.best_score_, 4))
print("Test F1:", round(f1_score(y_test, search.predict(X_test)), 4))
