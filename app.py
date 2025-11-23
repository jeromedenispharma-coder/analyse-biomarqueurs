import os
from uuid import uuid4

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, send_file, abort
)

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use('Agg')  # backend sans interface graphique (pour serveurs)
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.linear_model import LogisticRegression

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

# -------------------------
# Configuration Flask
# -------------------------

app = Flask(__name__)
app.secret_key = "change-me-in-production"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
PLOTS_FOLDER = os.path.join(BASE_DIR, "static", "plots")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PLOTS_FOLDER, exist_ok=True)

# Stockage en mémoire (simple, pour démo / dev)
DATASETS = {}  # dataset_id -> pandas.DataFrame


# -------------------------
# Utilitaires
# -------------------------

def get_dataset_or_404(dataset_id: str) -> pd.DataFrame:
    df = DATASETS.get(dataset_id)
    if df is None:
        abort(404, description="Jeu de données introuvable. Veuillez recharger votre fichier.")
    return df


# -------------------------
# Routes
# -------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if not file or file.filename == "":
        flash("Veuillez sélectionner un fichier Excel ou CSV.", "danger")
        return redirect(url_for("index"))

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".xlsx", ".xls", ".csv"]:
        flash("Format non supporté. Utilisez .xlsx, .xls ou .csv.", "danger")
        return redirect(url_for("index"))

    temp_filename = f"{uuid4().hex}{ext}"
    temp_path = os.path.join(UPLOAD_FOLDER, temp_filename)
    file.save(temp_path)

    # Lecture du fichier
    try:
        if ext in [".xlsx", ".xls"]:
            df = pd.read_excel(temp_path)
        else:
            df = pd.read_csv(temp_path)
    except Exception as e:
        flash(f"Erreur lors de la lecture du fichier : {e}", "danger")
        return redirect(url_for("index"))

    if df.empty:
        flash("Le fichier semble vide.", "warning")
        return redirect(url_for("index"))

    dataset_id = uuid4().hex
    DATASETS[dataset_id] = df

    flash("Fichier chargé avec succès.", "success")
    return redirect(url_for("analyze", dataset_id=dataset_id))


@app.route("/analyze/<dataset_id>")
def analyze(dataset_id):
    df = get_dataset_or_404(dataset_id)
    preview_html = df.head().to_html(
        classes="table table-striped table-sm table-bordered",
        index=False,
        border=0
    )
    colnames = list(df.columns)
    return render_template(
        "analyze.html",
        dataset_id=dataset_id,
        preview_html=preview_html,
        colnames=colnames
    )


@app.route("/roc/<dataset_id>", methods=["POST"])
def roc_analysis(dataset_id):
    df = get_dataset_or_404(dataset_id)

    outcome_col = request.form.get("outcome_col", "").strip()
    biomarker_cols_raw = request.form.get("biomarker_cols", "").strip()
    positive_label = request.form.get("positive_label", "1").strip()

    if not outcome_col or not biomarker_cols_raw:
        flash("Veuillez préciser la colonne de vérité terrain et au moins un biomarqueur.", "danger")
        return redirect(url_for("analyze", dataset_id=dataset_id))

    if outcome_col not in df.columns:
        flash(f"Colonne {outcome_col} introuvable.", "danger")
        return redirect(url_for("analyze", dataset_id=dataset_id))

    biomarker_cols = [c.strip() for c in biomarker_cols_raw.split(",") if c.strip()]

    # Construction du vecteur y (0/1) à partir du label positif
    y_raw = df[outcome_col]
    y = (y_raw.astype(str) == positive_label).astype(int)

    results = []

    # Analyses ROC individuelles
    for col in biomarker_cols:
        if col not in df.columns:
            flash(f"Biomarqueur {col} introuvable (ignoré).", "warning")
            continue

        x = pd.to_numeric(df[col], errors="coerce")
        mask = x.notna() & y.notna()

        if mask.sum() < 10:
            flash(f"Trop peu de valeurs valides pour {col} (n<{10}).", "warning")
            continue

        try:
            fpr, tpr, _ = roc_curve(y[mask], x[mask])
            auc = roc_auc_score(y[mask], x[mask])
        except Exception as e:
            flash(f"Erreur ROC pour {col} : {e}", "warning")
            continue

        plot_filename = f"roc_{dataset_id}_{col}_{uuid4().hex}.png"
        plot_path = os.path.join(PLOTS_FOLDER, plot_filename)

        plt.figure()
        plt.plot(fpr, tpr, lw=1.5, label=f"{col} (AUC = {auc:.3f})")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("1 - Spécificité")
        plt.ylabel("Sensibilité")
        plt.title(f"Courbe ROC - {col}")
        plt.legend(loc="lower right")
        plt.grid(True, linestyle=":", linewidth=0.5)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()

        results.append({
            "name": col,
            "auc": auc,
            "n": int(mask.sum()),
            "plot_file": plot_filename
        })

    # Combinaison via régression logistique si >1 biomarqueur
    combo_result = None
    if len(biomarker_cols) > 1:
        X = df[biomarker_cols].apply(pd.to_numeric, errors="coerce")
        mask = X.notna().all(axis=1) & y.notna()

        if mask.sum() >= 20:
            try:
                model = LogisticRegression(max_iter=1000)
                model.fit(X[mask], y[mask])
                proba = model.predict_proba(X[mask])[:, 1]
                fpr, tpr, _ = roc_curve(y[mask], proba)
                auc = roc_auc_score(y[mask], proba)

                plot_filename = f"roc_{dataset_id}_combo_{uuid4().hex}.png"
                plot_path = os.path.join(PLOTS_FOLDER, plot_filename)

                plt.figure()
                plt.plot(fpr, tpr, lw=1.5, label=f"Combinaison (AUC = {auc:.3f})")
                plt.plot([0, 1], [0, 1], linestyle="--")
                plt.xlabel("1 - Spécificité")
                plt.ylabel("Sensibilité")
                plt.title("Courbe ROC - Combinaison (régression logistique)")
                plt.legend(loc="lower right")
                plt.grid(True, linestyle=":", linewidth=0.5)
                plt.tight_layout()
                plt.savefig(plot_path, dpi=300)
                plt.close()

                combo_result = {
                    "name": "Combinaison (régression logistique)",
                    "auc": auc,
                    "n": int(mask.sum()),
                    "plot_file": plot_filename,
                    "coeffs": list(zip(biomarker_cols, model.coef_[0]))
                }

            except Exception as e:
                flash(f"Erreur lors de la régression logistique : {e}", "warning")

    if not results and combo_result is None:
        flash("Aucune courbe ROC n'a pu être générée.", "danger")
        return redirect(url_for("analyze", dataset_id=dataset_id))

    return render_template(
        "roc_results.html",
        dataset_id=dataset_id,
        outcome_col=outcome_col,
        positive_label=positive_label,
        results=results,
        combo_result=combo_result
    )


@app.route("/survival/<dataset_id>", methods=["POST"])
def survival_analysis(dataset_id):
    df = get_dataset_or_404(dataset_id)

    time_col = request.form.get("time_col", "").strip()
    event_col = request.form.get("event_col", "").strip()
    biomarker_col = request.form.get("biomarker_col", "").strip()

    if not time_col or not event_col or not biomarker_col:
        flash("Veuillez préciser les colonnes de temps, d'évènement et le biomarqueur.", "danger")
        return redirect(url_for("analyze", dataset_id=dataset_id))

    for col in [time_col, event_col, biomarker_col]:
        if col not in df.columns:
            flash(f"Colonne {col} introuvable.", "danger")
            return redirect(url_for("analyze", dataset_id=dataset_id))

    # Nettoyage et conversions
    tmp = df[[time_col, event_col, biomarker_col]].copy()
    tmp[time_col] = pd.to_numeric(tmp[time_col], errors="coerce")
    tmp[event_col] = pd.to_numeric(tmp[event_col], errors="coerce")
    tmp[biomarker_col] = pd.to_numeric(tmp[biomarker_col], errors="coerce")

    tmp = tmp.dropna()
    tmp[event_col] = (tmp[event_col] > 0).astype(int)

    if tmp.shape[0] < 20:
        flash("Trop peu d'observations complètes pour l'analyse de survie (n<20).", "danger")
        return redirect(url_for("analyze", dataset_id=dataset_id))

    # Groupe haut vs bas (médians)
    median_value = tmp[biomarker_col].median()
    low_group = tmp[tmp[biomarker_col] <= median_value]
    high_group = tmp[tmp[biomarker_col] > median_value]

    kmf = KaplanMeierFitter()

    plot_filename = f"km_{dataset_id}_{biomarker_col}_{uuid4().hex}.png"
    plot_path = os.path.join(PLOTS_FOLDER, plot_filename)

    plt.figure()
    kmf.fit(low_group[time_col], event_observed=low_group[event_col], label=f"{biomarker_col} bas (≤ médiane)")
    kmf.plot_survival_function(ci_show=True)
    kmf.fit(high_group[time_col], event_observed=high_group[event_col], label=f"{biomarker_col} haut (> médiane)")
    kmf.plot_survival_function(ci_show=True)

    plt.xlabel("Temps")
    plt.ylabel("Probabilité de survie")
    plt.title(f"Survie selon {biomarker_col}")
    plt.grid(True, linestyle=":", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()

    # Log-rank
    lr_res = logrank_test(
        low_group[time_col], high_group[time_col],
        event_observed_A=low_group[event_col],
        event_observed_B=high_group[event_col]
    )
    p_value = lr_res.p_value

    # Cox (HR)
    cph_df = tmp[[time_col, event_col, biomarker_col]].copy()
    cph = CoxPHFitter()
    cph.fit(cph_df, duration_col=time_col, event_col=event_col)
    hr = float(np.exp(cph.params_[biomarker_col]))
    ci = cph.confidence_intervals_.loc[biomarker_col]
    hr_low = float(np.exp(ci[0]))
    hr_high = float(np.exp(ci[1]))

    return render_template(
        "survival_results.html",
        dataset_id=dataset_id,
        time_col=time_col,
        event_col=event_col,
        biomarker_col=biomarker_col,
        plot_file=plot_filename,
        p_value=p_value,
        hr=hr,
        hr_low=hr_low,
        hr_high=hr_high,
        n=int(tmp.shape[0]),
        median_value=median_value
    )


@app.route("/score/<dataset_id>", methods=["POST"])
def create_score(dataset_id):
    df = get_dataset_or_404(dataset_id)

    score_name = request.form.get("score_name", "").strip()
    biomarker_cols_raw = request.form.get("score_biomarker_cols", "").strip()
    weights_raw = request.form.get("weights", "").strip()

    if not score_name or not biomarker_cols_raw or not weights_raw:
        flash("Nom du score, biomarqueurs et poids sont requis.", "danger")
        return redirect(url_for("analyze", dataset_id=dataset_id))

    biomarker_cols = [c.strip() for c in biomarker_cols_raw.split(",") if c.strip()]
    weights_str = [w.strip() for w in weights_raw.split(",") if w.strip()]

    if len(biomarker_cols) != len(weights_str):
        flash("Le nombre de biomarqueurs et de poids doit être identique.", "danger")
        return redirect(url_for("analyze", dataset_id=dataset_id))

    try:
        weights = [float(w) for w in weights_str]
    except ValueError:
        flash("Les poids doivent être des nombres.", "danger")
        return redirect(url_for("analyze", dataset_id=dataset_id))

    for col in biomarker_cols:
        if col not in df.columns:
            flash(f"Colonne {col} introuvable.", "danger")
            return redirect(url_for("analyze", dataset_id=dataset_id))

    score_series = pd.Series(0.0, index=df.index)
    for col, w in zip(biomarker_cols, weights):
        score_series = score_series + w * pd.to_numeric(df[col], errors="coerce")

    df[score_name] = score_series
    DATASETS[dataset_id] = df

    flash(f"Score '{score_name}' ajouté au jeu de données.", "success")
    return redirect(url_for("analyze", dataset_id=dataset_id))


@app.route("/download/<dataset_id>")
def download_dataset(dataset_id):
    df = get_dataset_or_404(dataset_id)
    out_path = os.path.join(UPLOAD_FOLDER, f"{dataset_id}_annotated.xlsx")
    df.to_excel(out_path, index=False)
    return send_file(out_path, as_attachment=True, download_name="biomarqueurs_annotes.xlsx")


if __name__ == "__main__":
    # Pour le développement local
    app.run(debug=True)
