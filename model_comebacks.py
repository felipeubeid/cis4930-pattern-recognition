"""
model_comebacks.py

This script merges all feature datasets and trains models
to predict successful soccer comebacks.

Models:
- Logistic Regression (baseline)
- Random Forest
- Gradient Boosting

Experiments:
- Performance features only
- Gameplay features only
- Roster features only
- Combined features

Outputs:
- Classification reports
- ROC-AUC scores
- Feature importance
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# 1. Load data ----------------------------------------------------------------------

comebacks = pd.read_csv("data/processed/Comebacks.csv")
gameplay = pd.read_csv("data/processed/GameplayFeatures.csv")
roster = pd.read_csv("data/processed/RosterFeatures.csv")
performance = pd.read_csv("data/processed/PerformanceFeatures.csv")

# 2. Clean feature datasets before merging ------------------------------------------

# Drop duplicate metadata columns (keep from Comebacks only)
cols_to_drop = ["is_home", "league", "year", "match_datetime", "is_comeback"]

gameplay = gameplay.drop(columns=cols_to_drop, errors="ignore")
roster = roster.drop(columns=cols_to_drop, errors="ignore")
performance = performance.drop(columns=cols_to_drop, errors="ignore")

# 3. Merge datasets -----------------------------------------------------------------

df = comebacks.merge(gameplay, on=["match_id", "team"], how="left")
df = df.merge(roster, on=["match_id", "team"], how="left")
df = df.merge(performance, on=["match_id", "team"], how="left")

# Remove any accidental duplicate columns
df = df.loc[:, ~df.columns.duplicated()]

# Fill missing values
df = df.fillna(0)

print("Final dataset shape:", df.shape)

# 4. Define target and features -----------------------------------------------------

# Target variable
y = df["is_comeback"].astype(int)

# Columns to drop to avoid leakage / metadata
drop_cols = [
    # From Comebacks / merged features
    "match_id",
    "team",
    "opponent",
    "match_datetime",
    "league",
    "year",
    "conceded_first",  # indicates if the team conceded first -> direct leakage
    
    # Drop post-match features that leak the outcome
    "team_goals",     # final score -> direct leakage
    "opp_goals",      # final score -> direct leakage
    "is_comeback",    # target variable
    "num_matches_total",    # not useful for prediction
    "num_matches_last_3",
    "num_matches_last_5",
    "total_yellow_cards",
    "total_red_cards",
    "any_yellow_card",
    "any_red_card",
    "yellow_per_player",
    "red_per_player"
]

# Final feature set for training
X = df.drop(columns=drop_cols)

# 5. Feature groups -----------------------------------------------------------------

id_cols = ["match_id", "team", "opponent", "league", "year", "match_datetime"]

comebacks_cols = [
    col for col in comebacks.columns
    if col in X.columns and col not in id_cols
]

gameplay_cols = [
    col for col in gameplay.columns
    if col in X.columns and col not in id_cols
]

roster_cols = [
    col for col in roster.columns
    if col in X.columns and col not in id_cols
]

performance_cols = [
    col for col in performance.columns
    if col in X.columns and col not in id_cols
]

# Debug check
print("\nSample cols in final dataset:", X)
print("\nTotal features:", len(X.columns))
print("\nSample comeback cols:", comebacks_cols)
print("\nSample gameplay cols:", gameplay_cols)
print("\nSample roster cols:", roster_cols)
print("\nSample performance cols:", performance_cols)
print("-" * 55)

# 6. Train/test split ---------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=16, stratify=y
)

# 7. Helper function ----------------------------------------------------------------

def evaluate_model(model, X_train, X_test, y_train, y_test, scale=False):

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    roc = roc_auc_score(y_test, y_prob)
    
    print(model.__class__.__name__)
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc)
    print("-" * 55)

    return model, roc

# 8. Experiments --------------------------------------------------------------------

roc_scores = {}

# Test models on different feature subsets to see which types of features are most predictive of comebacks
print("Gameplay Only:\n")
gam, roc_scores["Gameplay"] = evaluate_model(
    LogisticRegression(max_iter=1000),
    X_train[gameplay_cols],
    X_test[gameplay_cols],
    y_train, y_test,
    scale=True
)

print("Roster Only:\n")
rost, roc_scores["Roster"] = evaluate_model(
    LogisticRegression(max_iter=1000),
    X_train[roster_cols],
    X_test[roster_cols],
    y_train, y_test,
    scale=True
)

print("Performance Only:\n")
perf, roc_scores["Performance"] = evaluate_model(
    LogisticRegression(max_iter=1000),
    X_train[performance_cols],
    X_test[performance_cols],
    y_train, y_test,
    scale=True
)

# Assumes linear relationships between features and comeback success
print("Logistic Regression (Combined):\n")
log_model, roc_scores["Combined"] = evaluate_model(
    LogisticRegression(max_iter=1000),
    X_train,
    X_test,
    y_train, y_test,
    scale=True
)

# Can capture non-linear relationships and interactions between features
print("Random Forest:\n")
rf, roc_scores["Random Forest"] = evaluate_model(
    RandomForestClassifier(n_estimators=200, random_state=16),
    X_train,
    X_test,
    y_train, y_test
)

# Can capture non-linear relationships and interactions between features
print("Gradient Boosting:\n")
gb, roc_scores["Gradient Boosting"] = evaluate_model(
    GradientBoostingClassifier(),
    X_train,
    X_test,
    y_train, y_test
)

# 10. Feature importance ------------------------------------------------------------

# Positive coefficients indicate features that are associated with higher chances of a comeback
# Negative coefficients indicate features associated with lower chances of a comeback

print("Top Gameplay Features (Logistic Regression):\n")
scaler = StandardScaler()
Xg_scaled = scaler.fit_transform(X[gameplay_cols])
log_g = LogisticRegression(max_iter=1000)
log_g.fit(Xg_scaled, y)
coeffs_g = pd.Series(log_g.coef_[0], index=gameplay_cols)
print(coeffs_g.sort_values(key=abs, ascending=False).head(10))
print("-" * 55)


print("Top Roster Features (Logistic Regression):\n")
Xr_scaled = scaler.fit_transform(X[roster_cols])
log_r = LogisticRegression(max_iter=1000)
log_r.fit(Xr_scaled, y)
coeffs_r = pd.Series(log_r.coef_[0], index=roster_cols)
print(coeffs_r.sort_values(key=abs, ascending=False).head(10))
print("-" * 55)


print("Top Performance Features (Logistic Regression):\n")
Xp_scaled = scaler.fit_transform(X[performance_cols])
log_p = LogisticRegression(max_iter=1000)
log_p.fit(Xp_scaled, y)
coeffs_p = pd.Series(log_p.coef_[0], index=performance_cols)
print(coeffs_p.sort_values(key=abs, ascending=False).head(10))
print("-" * 55)

print("Logistic Regression Coefficients (Combined):\n")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
log_full = LogisticRegression(max_iter=1000)
log_full.fit(X_scaled, y)
coeffs = pd.Series(log_full.coef_[0], index=X.columns)
print(coeffs.sort_values(key=abs, ascending=False).head(15))
print("-" * 55)

# Results in terms of which features are most predictive of comebacks
print("Random Forest Feature Importance:\n")
importances = pd.Series(rf.feature_importances_, index=X.columns)
print(importances.sort_values(ascending=False).head(15))
print("-" * 55)

# Results in terms of which features are most predictive of comebacks
print("Gradient Boosting Feature Importance:\n")
gb_importances = pd.Series(gb.feature_importances_, index=X.columns)
print(gb_importances.sort_values(ascending=False).head(15))
print("-" * 55)

# 11. Class balance check -----------------------------------------------------------

print("Class distribution in target variable:\n")
print(y.value_counts(normalize=True))
print("-" * 55)

# 12. Visualization -----------------------------------------------------------------

# Mapping for more readable feature names in plots
feature_names = {
    "is_home": "Home Advantage",
    "conceded_first_minute": "Concede Minute",
    
    "shots_5": "Shots (5 min)",
    "shots_on_target_5": "Shots on Target (5 min)",
    "xg_5": "xG (5 min)",
    "avg_xg_per_shot_5": "Avg xG/Shot (5 min)",
    "pct_shots_inside_box_5": "% Box Shots (5 min)",
    
    "shots_10": "Shots (10 min)",
    "shots_on_target_10": "Shots on Target (10 min)",
    "xg_10": "xG (10 min)",
    "avg_xg_per_shot_10": "Avg xG/Shot (10 min)",
    "pct_shots_inside_box_10": "% Box Shots (10 min)",
    
    "shots_20": "Shots (20 min)",
    "shots_on_target_20": "Shots on Target (20 min)",
    "xg_20": "xG (20 min)",
    "avg_xg_per_shot_20": "Avg xG/Shot (20 min)",
    "pct_shots_inside_box_20": "% Box Shots (20 min)",

    "subs_after_5": "Subs (5 min)",
    "subs_after_10": "Subs (10 min)",
    "subs_after_20": "Subs (20 min)",
    "total_subs_after_concede": "Total Subs After Concede",
    "first_sub_minute": "First Sub Minute",
    "time_to_first_sub": "Time to First Sub",
    
    "elo_team": "Team Elo",
    "elo_opponent": "Opponent Elo",
    "elo_diff": "Elo Difference",
    "is_underdog": "Underdog",

    "points_per_game_last_3": "PPG (Last 3 Games)",
    "points_per_game_last_5": "PPG (Last 5 Games)",
    "wins_rate_last_5": "Win Rate (Last 5 Games)",
    "losses_rate_last_5": "Loss Rate (Last 5 Games)",
    "last_match_points": "Last Match Points",

    "goals_scored_per_game_last_5": "Goals Scored (Last 5 Games)",
    "goals_conceded_per_game_last_5": "Goals Conceded (Last 5 Games)",
    "goal_diff_per_game_last_5": "Goal Difference (Last 5 Games)",

    "venue_points_per_game": "Venue PPG",
}

# 12.1 Initialize PDF file ----------------------------------------------------------

pdf_path = "model_comeback_results.pdf"
with PdfPages(pdf_path) as pdf:

# 12.2 ROC Curves -------------------------------------------------------------------

    plt.figure(figsize=(10, 8))
    models = [log_model, rf, gb]
    model_names = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    
    for model, name in zip(models, model_names):
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = model.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name}")
    
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.grid(True)
    pdf.savefig()  # Save this figure
    plt.close()

# 12.3 Precision-Recall Curves ------------------------------------------------------

    # Show trade-off between precision and recall (how well the model identifies comebacks without too many false positives)
    plt.figure(figsize=(10, 8))
    for model, name in zip(models, model_names):
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = model.decision_function(X_test)
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        plt.plot(recall, precision, label=f"{name}")
    
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()
    plt.grid(True)
    pdf.savefig()
    plt.close()

# 12.3 Logistic Regression Coefficients ---------------------------------------------

    plt.figure(figsize=(10, 8))
    scaler = StandardScaler()
    Xg_scaled = scaler.fit_transform(X[gameplay_cols])
    log_g = LogisticRegression(max_iter=1000)
    log_g.fit(Xg_scaled, y)
    coeffs = pd.Series(log_g.coef_[0], index=gameplay_cols)
    top_coeffs = coeffs.sort_values(key=abs, ascending=False)
    top_coeffs.index = [feature_names.get(col, col) for col in top_coeffs.index]
    top_coeffs.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top Logistic Regression Coefficients (Gameplay)")
    plt.grid(axis="x")
    plt.tight_layout()
    pdf.savefig()
    plt.close()
    
    plt.figure(figsize=(10, 8))
    Xr_scaled = scaler.fit_transform(X[roster_cols])
    log_r = LogisticRegression(max_iter=1000)
    log_r.fit(Xr_scaled, y)
    coeffs = pd.Series(log_r.coef_[0], index=roster_cols)
    top_coeffs = coeffs.sort_values(key=abs, ascending=False)
    top_coeffs.index = [feature_names.get(col, col) for col in top_coeffs.index]
    top_coeffs.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top Logistic Regression Coefficients (Roster)")
    plt.grid(axis="x")
    plt.tight_layout()
    pdf.savefig()
    plt.close()
    
    plt.figure(figsize=(10, 8))
    Xp_scaled = scaler.fit_transform(X[performance_cols])
    log_p = LogisticRegression(max_iter=1000)
    log_p.fit(Xp_scaled, y)
    coeffs = pd.Series(log_p.coef_[0], index=performance_cols)
    top_coeffs = coeffs.sort_values(key=abs, ascending=False)
    top_coeffs.index = [feature_names.get(col, col) for col in top_coeffs.index]
    top_coeffs.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top Logistic Regression Coefficients (Performance)")
    plt.grid(axis="x")
    plt.tight_layout()
    pdf.savefig()
    plt.close()
    
    plt.figure(figsize=(10, 8))
    coeffs = pd.Series(log_full.coef_[0], index=X.columns)
    top_coeffs = coeffs.sort_values(key=abs, ascending=False).head(15)
    top_coeffs.index = [feature_names.get(col, col) for col in top_coeffs.index]
    top_coeffs.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top 15 Logistic Regression Coefficients (Combined)")
    plt.grid(axis="x")
    plt.tight_layout()  # Prevents cutting labels
    pdf.savefig()
    plt.close()

# 12.4 Random Forest Feature Importance ---------------------------------------------

    plt.figure(figsize=(10, 8))
    importances = pd.Series(rf.feature_importances_, index=X.columns)
    top_feats = importances.sort_values(ascending=False).head(15)
    top_feats.index = [feature_names.get(col, col) for col in top_feats.index]
    top_feats.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top 15 Random Forest Feature Importances")
    plt.grid(axis="x")
    plt.tight_layout()
    pdf.savefig()
    plt.close()

# 12.5 Gradient Boosting Feature Importance -----------------------------------------

    plt.figure(figsize=(10, 8))
    top_gb_feats = gb_importances.sort_values(ascending=False).head(15)
    top_gb_feats.index = [feature_names.get(col, col) for col in top_gb_feats.index]
    top_gb_feats.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top 15 Gradient Boosting Feature Importances")
    plt.grid(axis="x")
    plt.tight_layout() 
    pdf.savefig()
    plt.close()
    
# 12.6 ROC-AUC Bar Chart ------------------------------------------------------------

    plt.figure(figsize=(10, 8))
    keys = list(roc_scores.keys())[:3]
    values = [roc_scores[k] for k in keys]
    plt.bar(keys, values)
    plt.ylabel("ROC-AUC")
    plt.title("Predictive Power of Individual Feature Sets (ROC-AUC)")
    plt.ylim(0.5, 1.0)
    plt.grid(axis="y")
    plt.tight_layout()
    pdf.savefig()
    plt.close()

# 12.7 Comeback Rate vs Conceded Minute ---------------------------------------------

    df_plot = df.copy()
    # Bin minutes (0–10, 10–20, etc...)
    df_plot["minute_bin"] = pd.cut(
        df_plot["conceded_first_minute"],
        bins=range(0, 101, 10)
    )
    rate_by_minute = df_plot.groupby("minute_bin")["is_comeback"].mean()

    plt.figure(figsize=(10, 8))
    rate_by_minute.plot(kind="bar")
    plt.ylabel("Comeback Rate")
    plt.xlabel("Minute Conceded")
    plt.title("Comeback Rate vs Conceded Minute")
    plt.xticks(rotation=45)
    plt.grid(axis="y")
    plt.tight_layout()
    pdf.savefig()
    plt.close()
    
# 12.8 Comeback Rate vs Elo Difference ----------------------------------------------

    # Elo difference = team Elo - opponent Elo
    # Higher Elo difference means the team is "stronger" than the opponent
    # Lower Elo difference means the team is "weaker" than the opponent
    df_plot = df.copy()
    df_plot["elo_bin"] = pd.cut(df_plot["elo_diff"], bins=10)
    elo_rate = df_plot.groupby("elo_bin")["is_comeback"].mean()

    plt.figure(figsize=(10, 8))
    elo_rate.plot(kind="line", marker="o")
    plt.ylabel("Comeback Rate")
    plt.xlabel("Elo Difference")
    plt.title("Comeback Rate vs Elo Difference")
    plt.grid(True)
    plt.tight_layout()
    pdf.savefig()
    plt.close()

print(f"All plots saved to {pdf_path}")