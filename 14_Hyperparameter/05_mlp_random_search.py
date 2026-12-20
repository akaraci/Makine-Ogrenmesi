"""Örnek 5: YSA hiperparametreleri — MLPClassifier üzerinde RandomizedSearchCV."""
import warnings
from scipy.stats import loguniform
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
pipe = Pipeline([
    ("scale", StandardScaler()),
    ("mlp", MLPClassifier(max_iter=300, early_stopping=True,
                          n_iter_no_change=12, random_state=42)),
])
search = RandomizedSearchCV(
    pipe,
    param_distributions={
        "mlp__hidden_layer_sizes": [(16,), (32,), (64,), (32, 16)],
        "mlp__alpha": loguniform(1e-5, 1e-1),
        "mlp__learning_rate_init": loguniform(1e-4, 1e-2),
        "mlp__batch_size": [16, 32, 64],
    },
    n_iter=12,
    scoring="f1_macro",
    cv=StratifiedKFold(3, shuffle=True, random_state=42),
    random_state=42,
    n_jobs=1,
)
search.fit(X_train, y_train)
print("En iyi CV F1-macro:", round(search.best_score_, 4))
print("En iyi hiperparametreler:", search.best_params_)
print("Test F1-macro:", round(f1_score(y_test, search.predict(X_test), average="macro"), 4))
