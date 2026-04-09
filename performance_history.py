"""
performance_history.py

This script extracts team strength and recent performance features
for matches where a team conceded first.

Features include Elo ratings and recent match performance.

Input:
- MatchData.csv
- ClubElo.csv
- Comebacks.csv

Output:
- PerformanceFeatures.csv
"""

import pandas as pd


# 1. Load data ----------------------------------------------------------------------

matches = pd.read_csv("data/raw/MatchData.csv")
elo = pd.read_csv("data/raw/ClubElo.csv")
comebacks = pd.read_csv("data/processed/Comebacks.csv")

matches["match_datetime"] = pd.to_datetime(matches["match_datetime"])
elo["date"] = pd.to_datetime(elo["date"])
comebacks["match_datetime"] = pd.to_datetime(comebacks["match_datetime"])


# 2. Prepare match data -------------------------------------------------------------

# Create team-level dataset (home + away)

home_df = matches.rename(columns={
    "home_team": "team",
    "away_team": "opponent",
    "home_goals": "goals_for",
    "away_goals": "goals_against"
}).copy()

home_df["is_home"] = True

away_df = matches.rename(columns={
    "away_team": "team",
    "home_team": "opponent",
    "away_goals": "goals_for",
    "home_goals": "goals_against"
}).copy()

away_df["is_home"] = False

team_matches = pd.concat([home_df, away_df], ignore_index=True)

# Compute match points
team_matches["points"] = 0
team_matches.loc[
    team_matches["goals_for"] > team_matches["goals_against"], "points"
] = 3
team_matches.loc[
    team_matches["goals_for"] == team_matches["goals_against"], "points"
] = 1

# Sort for rolling features
team_matches = team_matches.sort_values(["team", "match_datetime"])


# 3. Prepare Elo --------------------------------------------------------------------

elo = elo.rename(columns={
    "h_team": "home_team",
    "a_team": "away_team"
})

# Align date format
matches["date"] = matches["match_datetime"].dt.date
elo["date"] = elo["date"].dt.date

matches = matches.merge(
    elo,
    on=["home_team", "away_team", "date"],
    how="left"
)


# 4. Initialize feature list --------------------------------------------------------

features_list = []


# 5. Loop through each comeback -----------------------------------------------------

# Create a lookup table for fast match access by match_id
match_lookup = matches.set_index("match_id")

for idx, row in comebacks.iterrows():
    match_id = row["match_id"]
    team = row["team"]
    is_home = row["is_home"]
    match_time = row["match_datetime"]

    # 5.1 Get match row (with Elo)
    # Elo is a measure of team strength based on historical performance
    match_row = match_lookup.loc[match_id]

    if is_home:
        elo_team = match_row["HomeTeamElo"]
        elo_opp = match_row["AwayTeamElo"]
    else:
        elo_team = match_row["AwayTeamElo"]
        elo_opp = match_row["HomeTeamElo"]

    elo_diff = elo_team - elo_opp
    is_underdog = True if elo_diff < 0 else False


    # 5.2 Get team match history before this match
    team_history = team_matches[
        (team_matches["team"] == team) &
        (team_matches["match_datetime"] < match_time)
    ].sort_values("match_datetime")


    # Last N matches helper
    # tail() is used to get the most recent matches, but we need to check if there are enough matches first
    last_3 = team_history.tail(3)
    last_5 = team_history.tail(5)

    # Number of matches (for normalization + model awareness)
    num_matches_total = len(team_history)
    num_last_3 = len(last_3)
    num_last_5 = len(last_5)

    # Points (raw totals)
    points_last_3 = last_3["points"].sum() if num_last_3 > 0 else 0
    points_last_5 = last_5["points"].sum() if num_last_5 > 0 else 0

    # Wins/losses (raw counts)
    wins_last_5 = (last_5["points"] == 3).sum()
    losses_last_5 = (last_5["points"] == 0).sum()

    # Last match result
    if num_matches_total > 0:
        last_match_points = team_history.iloc[-1]["points"]
    else:
        last_match_points = 0

    # Goals (raw totals)
    goals_scored_last_5 = last_5["goals_for"].sum()
    goals_conceded_last_5 = last_5["goals_against"].sum()

    # Venue-specific form
    # We look at the last 5 matches at the same venue (home or away) to capture any venue-specific performance trends
    venue_history = team_history[team_history["is_home"] == is_home].tail(5)

    num_venue = len(venue_history)
    venue_points_last_5 = venue_history["points"].sum() if num_venue > 0 else 0


    # 5.3 Normalize features (per-game metrics)
    # This avoids misleading comparisons early in the season
    points_per_game_last_3 = (points_last_3 / num_last_3 if num_last_3 > 0 else 0)
    points_per_game_last_5 = (points_last_5 / num_last_5 if num_last_5 > 0 else 0)
    wins_rate_last_5 = (wins_last_5 / num_last_5 if num_last_5 > 0 else 0)
    losses_rate_last_5 = (losses_last_5 / num_last_5 if num_last_5 > 0 else 0)
    goals_scored_per_game_last_5 = (goals_scored_last_5 / num_last_5 if num_last_5 > 0 else 0)
    goals_conceded_per_game_last_5 = (goals_conceded_last_5 / num_last_5 if num_last_5 > 0 else 0)
    goal_diff_per_game_last_5 = ((goals_scored_last_5 - goals_conceded_last_5) / num_last_5 if num_last_5 > 0 else 0)
    venue_points_per_game = (venue_points_last_5 / num_venue if num_venue > 0 else 0)

    # 6. Compile features -----------------------------------------------------------

    features = {
        "match_id": match_id,
        "team": team,
        "is_home": is_home,
        "league": row["league"],
        "year": row["year"],
        "match_datetime": match_time,
        "is_comeback": row["is_comeback"],

        "elo_team": elo_team,
        "elo_opponent": elo_opp,
        "elo_diff": elo_diff,
        "is_underdog": is_underdog,

        "points_per_game_last_3": points_per_game_last_3,
        "points_per_game_last_5": points_per_game_last_5,
        "wins_rate_last_5": wins_rate_last_5,
        "losses_rate_last_5": losses_rate_last_5,
        "last_match_points": last_match_points,

        "goals_scored_per_game_last_5": goals_scored_per_game_last_5,
        "goals_conceded_per_game_last_5": goals_conceded_per_game_last_5,
        "goal_diff_per_game_last_5": goal_diff_per_game_last_5,

        "venue_points_per_game": venue_points_per_game,

        "num_matches_total": num_matches_total,
        "num_matches_last_3": num_last_3,
        "num_matches_last_5": num_last_5
    }

    features_list.append(features)


# 7. Convert to DataFrame and Save --------------------------------------------------

performance_features = pd.DataFrame(features_list)

league_order = ["EPL", "La_liga", "Serie_A", "Bundesliga", "Ligue_1"]

performance_features["league"] = pd.Categorical(
    performance_features["league"],
    categories=league_order,
    ordered=True
)

performance_features = performance_features.sort_values(
    by=["league", "match_datetime"]
)

performance_features.to_csv(
    "data/processed/PerformanceFeatures.csv",
    index=False
)

print(f"Processed {len(performance_features)} comeback team-matches")

print(
    "Average Elo diff:",
    performance_features["elo_diff"].mean()
)

print(
    "Average points per game last 5:",
    performance_features["points_per_game_last_5"].mean()
)

print("Saved data/processed/PerformanceFeatures.csv")