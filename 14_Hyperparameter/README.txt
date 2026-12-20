MAKİNE ÖĞRENMESİNİN TEMELLERİ — HAFTA 9
Hiperparametre Optimizasyonu: Python Uygulama Dosyaları

İÇERİK
01_knn_grid_wine.py       Wine veri kümesi üzerinde KNN + GridSearchCV, Pipeline
02_svm_moons.py           make_moons üzerinde RBF-SVM için C ve gamma araması
03_random_search_rf.py    Dengesiz sınıflı sentetik veride RandomForest + RandomizedSearchCV
04_bayes_optuna.py        Optuna TPE ile SVM hiperparametre optimizasyonu
05_mlp_random_search.py  Yapay sinir ağı (MLPClassifier) için RandomizedSearchCV
requirements.txt         Gereken Python paketleri
assets/                  Sunuda kullanılan sonuç grafikleri

KURULUM
Windows (Anaconda Prompt veya terminal):
  python -m pip install -r requirements.txt

ÇALIŞTIRMA
  python 01_knn_grid_wine.py
  python 02_svm_moons.py
  python 03_random_search_rf.py
  python 04_bayes_optuna.py
  python 05_mlp_random_search.py

TÜM DOSYALAR HAZIR VERİ SETLERİNİ KULLANIR
- Wine: scikit-learn içinde hazır veri seti.
- make_moons ve make_classification: scikit-learn ile üretilen sentetik veri.
- Ayrı veri indirme gerekmiyor.

DOĞRULANMIŞ ÖRNEK ÇIKTILAR (random_state=42)
01  KNN        24 aday | CV F1-macro 0.9789 | Test F1-macro 1.0000
02  SVM        16 aday | CV F1 0.9457 | Test F1 0.9412
03  RF         12 aday | CV F1 0.6248 | Test F1 0.5542
04  Optuna     20 trial| CV F1 0.9374 | Test F1 0.9400
05  MLP        12 aday | CV F1-macro 0.9661 | Test F1-macro 0.9407

Notlar:
- Bunlar belirli veri kümesi ve ayarlara ait öğretim amaçlı sonuçlardır; genellenemez.
- CV puanları tuning sırasında; test puanları son modelde hesaplanır.
- Ön işlem Pipeline ile CV katlarının içinde öğrenilir; test veri sızıntısı önlenir.
- Slaytlardaki kodlar, okunabilirlik için sadeleştirilmiş alıntılardır;
  tam çalıştırılabilir sürümler bu klasördedir.
- Optuna örneği TPE arama yaklaşımı kullanır; TPE, klasik Gaussian Process ile bire bir aynı değildir.
- Çoklu işlem, BLAS kitaplıkları, sürümler ve rassal varyasyon süreleri etkileyebilir.

RESMİ KAYNAKLAR
https://scikit-learn.org/stable/modules/grid_search.html
https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html
https://optuna.readthedocs.io/
