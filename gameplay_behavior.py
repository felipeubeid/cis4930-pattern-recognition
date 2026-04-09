"""
gameplay_behavior.py

This script extracts gameplay behavior features for successful comeback matches.
It uses event-level shot data, team rosters, and the list of successful comebacks. 
Features are calculated relative to the minute a team conceded the first goal.

Input:
- Shots.csv (event-level shot data)
- Comebacks.csv (team-match level successful comebacks)

Output:
- GameplayFeatures.csv (team-match level gameplay behavior features)
"""

import pandas as pd

# 1. Load raw data ------------------------------------------------------------------

shots = pd.read_csv("data/raw/Shots.csv")
comebacks = pd.read_csv("data/processed/Comebacks.csv")

# Convert match_datetime to datetime
comebacks["match_datetime"] = pd.to_datetime(comebacks["match_datetime"])

# 2. Get match ids ------------------------------------------------------------------

# Only consider matches where a team conceded first (all situations)
match_ids = comebacks["match_id"].unique()
shots = shots[shots["match_id"].isin(match_ids)]

# 3. Initialize feature list --------------------------------------------------------

features_list = []

# 4. Loop through each team-match in comebacks --------------------------------------

for idx, row in comebacks.iterrows():
    match_id = row["match_id"]
    team = row["team"]
    side = "h" if row["is_home"] else "a"
    conceded_minute = row["conceded_first_minute"]

    # 4.1. Filter shots for this team and match
    team_shots = shots[(shots["match_id"] == match_id) & (shots["h_a"] == side)]
    
    # 4.2. Filter shots after conceding within 5 minutes
    shots_after_concede_5 = team_shots[
        (team_shots["minute"] > conceded_minute) &
        (team_shots["minute"] <= conceded_minute + 5)
    ]
    
    total_shots_5 = len(shots_after_concede_5)
    shots_on_target_5 = shots_after_concede_5["result"].isin(["Goal", "SavedShot"]).sum()  # Treat goals and saved shots as on target
    xg_5 = shots_after_concede_5["xG"].sum() # Total expected goals from shots after conceding within 5 minutes
    avg_xg_per_shot_5 = shots_after_concede_5["xG"].mean() if total_shots_5 > 0 else 0
    
    # 4.3. Filter shots after conceding within 10 minutes
    shots_after_concede_10 = team_shots[
        (team_shots["minute"] > conceded_minute) &
        (team_shots["minute"] <= conceded_minute + 10)
    ]
    
    total_shots_10 = len(shots_after_concede_10)
    shots_on_target_10 = shots_after_concede_10["result"].isin(["Goal", "SavedShot"]).sum()  # Treat goals and saved shots as on target
    xg_10 = shots_after_concede_10["xG"].sum() # Total expected goals from shots after conceding within 10 minutes
    avg_xg_per_shot_10 = shots_after_concede_10["xG"].mean() if total_shots_10 > 0 else 0
    
    # 4.4. Filter shots after conceding within 20 minutes
    shots_after_concede_20 = team_shots[
        (team_shots["minute"] > conceded_minute) &
        (team_shots["minute"] <= conceded_minute + 20)
    ]
    
    total_shots_20 = len(shots_after_concede_20)
    shots_on_target_20 = shots_after_concede_20["result"].isin(["Goal", "SavedShot"]).sum()  # Treat goals and saved shots as on target
    xg_20 = shots_after_concede_20["xG"].sum() # Total expected goals from shots after conceding within 20 minutes
    avg_xg_per_shot_20 = shots_after_concede_20["xG"].mean() if total_shots_20 > 0 else 0
    
    # 4.5 Calculate shot style features
    shots_inside_box_5 = shots_after_concede_5[
        (shots_after_concede_5["X"] >= 0.85)
        & (shots_after_concede_5["Y"] >= 0.2)
        & (shots_after_concede_5["Y"] <= 0.8)
    ]
    pct_shots_inside_box_5 = (len(shots_inside_box_5) / total_shots_5 if total_shots_5 > 0 else 0)
    
    shots_inside_box_10 = shots_after_concede_10[
        (shots_after_concede_10["X"] >= 0.85)
        & (shots_after_concede_10["Y"] >= 0.2)
        & (shots_after_concede_10["Y"] <= 0.8)
    ]
    pct_shots_inside_box_10 = (len(shots_inside_box_10) / total_shots_10 if total_shots_10 > 0 else 0)

    shots_inside_box_20 = shots_after_concede_20[
        (shots_after_concede_20["X"] >= 0.85)
        & (shots_after_concede_20["Y"] >= 0.2)
        & (shots_after_concede_20["Y"] <= 0.8)
    ]
    pct_shots_inside_box_20 = (len(shots_inside_box_20) / total_shots_20 if total_shots_20 > 0 else 0)
    
    # 5. Compile Features -----------------------------------------------------------
    
    features = {
        "match_id": match_id,
        "team": team,
        "is_home": row["is_home"],
        "league": row["league"],
        "year": row["year"],
        "match_datetime": row["match_datetime"],
        "is_comeback": row["is_comeback"],
        
        "shots_5": total_shots_5,
        "shots_on_target_5": shots_on_target_5,
        "xg_5": xg_5,
        "avg_xg_per_shot_5": avg_xg_per_shot_5,
        "pct_shots_inside_box_5": pct_shots_inside_box_5,
        
        "shots_10": total_shots_10,
        "shots_on_target_10": shots_on_target_10,
        "xg_10": xg_10,
        "avg_xg_per_shot_10": avg_xg_per_shot_10,
        "pct_shots_inside_box_10": pct_shots_inside_box_10,
        
        "shots_20": total_shots_20,
        "shots_on_target_20": shots_on_target_20,
        "xg_20": xg_20,
        "avg_xg_per_shot_20": avg_xg_per_shot_20,
        "pct_shots_inside_box_20": pct_shots_inside_box_20,
    }
    
    features_list.append(features)

# 6. Convert to DataFrame and Save --------------------------------------------------

gameplay_features = pd.DataFrame(features_list)

# Sort by league and match date
league_order = ["EPL", "La_liga", "Serie_A", "Bundesliga", "Ligue_1"]

gameplay_features["league"] = pd.Categorical(
    gameplay_features["league"],
    categories=league_order,
    ordered=True
)
gameplay_features = gameplay_features.sort_values(by=["league", "match_datetime"])

gameplay_features.to_csv("data/processed/GameplayFeatures.csv", index=False)

print(f"Processed {len(gameplay_features)} team-match rows.")
print("Average shots after concede (10 min):", gameplay_features["shots_10"].mean())
print("Saved data/processed/GameplayFeatures.csv")

print(gameplay_features.isna().sum())

