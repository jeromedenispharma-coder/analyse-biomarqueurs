# Analyse des performances de biomarqueurs en oncologie

Application Flask pour analyser des biomarqueurs :
- ROC / AUC (biomarqueurs seuls et combinaison par régression logistique)
- Analyse de survie (Kaplan-Meier, log-rank, modèle de Cox)
- Création de scores composites

## Installation

```bash
python -m venv venv
source venv/bin/activate  # sous Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Puis ouvrir http://127.0.0.1:5000 dans un navigateur.
