# Pipeline MLOps Iris : DVC, Backblaze B2, CML & GHCR

Ce projet implémente un pipeline Machine Learning reproductible et automatisé sur le jeu de données **Iris**, combinant le versionnement des données et modèles avec **DVC**, le stockage distant sur **Backblaze B2**, l'intégration continue et le reporting automatique via **GitHub Actions + CML**, ainsi que le déploiement conteneurisé sur **GitHub Container Registry (GHCR)**.

---

## Architecture & Outils

| Composant | Rôle dans le pipeline |
| :--- | :--- |
| **DVC (Data Version Control)** | Orchestration des étapes du pipeline (`dvc.yaml`, `dvc.lock`) et suivi des artefacts et métriques |
| **Backblaze B2 (S3-compatible)** | Stockage distant (`b2remote`) des jeux de données prétraités et des modèles entraînés |
| **GitHub Actions** | Automatisation CI/CD sur `pull_request` et `push` vers `main` |
| **CML (Continuous Machine Learning)** | Génération et publication automatique des rapports de métriques dans les Pull Requests |
| **Docker & GHCR** | Construction et publication de l'image de production `ghcr.io/houdariyad-etu-gif/iris-production:latest` |

---

## Structure du projet

```text
ml-dvc-iris/
├── .github/
│   └── workflows/
│       └── mlops-pipeline.yml    # Workflow CI/CD (DVC + B2 + CML + GHCR)
├── data/
│   ├── iris.csv                  # Jeu de données brut
│   └── iris_preprocessed.csv     # Données prétraitées (gérées par DVC)
├── metrics/
│   ├── train_metrics.json        # Métriques sur le jeu de test
│   ├── eval_metrics.json         # Métriques d'évaluation complète
│   ├── class_metrics.json        # Precision, Recall et F1-score par classe
│   ├── feature_importances.json  # Importance des variables du modèle
│   └── best_metrics.json         # Résumé du meilleur modèle retenu
├── models/
│   └── random_forest.pkl         # Modèle Random Forest entraîné (suivi par DVC)
├── scripts/
│   ├── preprocess.py             # Étape prepare : nettoyage et préparation
│   └── deploy.py                 # Étape deploy : sélection du modèle de production
├── src/
│   ├── train.py                  # Étape train : entraînement Random Forest
│   └── evaluate.py               # Étape evaluate : évaluation et calcul des scores
├── Dockerfile                    # Image Docker de production
├── dvc.yaml                      # Définition des étapes du pipeline DVC
├── dvc.lock                      # Empreintes exactes des dépendances et sorties
├── params.yaml                   # Hyperparamètres du modèle
└── requirements.txt              # Dépendances Python
```

---

## Étapes du pipeline DVC (`dvc.yaml`)

1. **`prepare` (`scripts/preprocess.py`)** : Prétraitement des données Iris et génération de `data/iris_preprocessed.csv`.
2. **`train` (`src/train.py`)** : Entraînement d'un classifieur `RandomForestClassifier` selon `params.yaml` et sauvegarde de `models/random_forest.pkl`.
3. **`evaluate` (`src/evaluate.py`)** : Évaluation globale et par classe (`metrics/eval_metrics.json`, `metrics/class_metrics.json`).
4. **`deploy` (`scripts/deploy.py`)** : Validation et export des métriques du modèle de production (`metrics/best_metrics.json`).

---

## Résultats obtenus

* **Modèle retenu :** `models/random_forest.pkl`
* **Accuracy (test split) :** `0.9333`
* **Accuracy (données complètes) :** `0.9867`
* **Variables les plus importantes :** `petal width (cm)` (`0.4381`) et `petal length (cm)` (`0.4316`)

---

## Exécution en local

### 1. Cloner le dépôt et installer les dépendances
```bash
git clone https://github.com/houdariyad-etu-gif/ml-dvc-iris-.git
cd ml-dvc-iris-
python -m venv .venv
# Windows PowerShell :
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configurer les accès Backblaze B2 et récupérer les artefacts
```bash
export AWS_ACCESS_KEY_ID="<votre_key_id>"
export AWS_SECRET_ACCESS_KEY="<votre_application_key>"
export AWS_DEFAULT_REGION="us-east-005"

dvc pull
```

### 3. Reproduire le pipeline
```bash
dvc repro
```

---

## Workflow CI/CD & Conteneurisation

* **Sur Pull Request (`pull_request` → `main`) :**
  * Récupération du cache DVC depuis Backblaze B2 (`dvc pull`).
  * Réexécution du pipeline (`dvc repro`) et comparaison des métriques.
  * Publication automatique d'un rapport **CML** en commentaire de la PR.
* **Sur Push (`push` → `main`) :**
  * Mise à jour des artefacts sur Backblaze B2 (`dvc push`) et commit automatique de `dvc.lock` et des métriques.
  * Construction et publication de l'image Docker de production sur **GHCR** :
    ```bash
    docker pull ghcr.io/houdariyad-etu-gif/iris-production:latest
    ```
