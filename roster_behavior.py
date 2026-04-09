"""
roster_behavior.py

This script extracts substitution and discipline (cards) behavior features
for matches where a team conceded first.

Features are calculated relative to the minute a team conceded the first goal.

Input:
- Rosters.csv (player match appearances, substitutions, cards)
- Comebacks.csv (team-match level successful comebacks)

Output:
- RosterFeatures.csv (team-match level features)
"""

import pandas as pd


# 1. Load data ----------------------------------------------------------------------

rosters = pd.read_csv("data/raw/Rosters.csv")
comebacks = pd.read_csv("data/processed/Comebacks.csv")

comebacks["match_datetime"] = pd.to_datetime(comebacks["match_datetime"])


# 2. Get match ids ------------------------------------------------------------------

match_ids = comebacks["match_id"].unique()
rosters = rosters[rosters["match_id"].isin(match_ids)]


# 3. Initialize feature list --------------------------------------------------------

features_list = []


# 4. Loop through each team-match in comebacks --------------------------------------

for idx, row in comebacks.iterrows():

    match_id = row["match_id"]
    team = row["team"]
    side = "h" if row["is_home"] else "a"
    conceded_minute = row["conceded_first_minute"]

    match_rosters = rosters[
        (rosters["match_id"] == match_id) &
        (rosters["h_a"] == side)
    ]


    # 4.1 Substitution behavior -----------------------------------------------------

    # Estimate match length (usually ~90 + stoppage time)
    match_length = match_rosters["time"].max()

    # Players who came on as substitutes
    subs = match_rosters[match_rosters["roster_in"].notna()].copy()

    # Estimate substitution minute
    subs["sub_minute"] = match_length - subs["time"]

    # Substitutions after conceding
    subs_after_5 = (
        (subs["sub_minute"] > conceded_minute) &
        (subs["sub_minute"] <= conceded_minute + 5)
    ).sum()

    subs_after_10 = (
        (subs["sub_minute"] > conceded_minute) &
        (subs["sub_minute"] <= conceded_minute + 10)
    ).sum()

    subs_after_20 = (
        (subs["sub_minute"] > conceded_minute) &
        (subs["sub_minute"] <= conceded_minute + 20)
    ).sum()

    total_subs_after = (subs["sub_minute"] > conceded_minute).sum()

    subs_after = subs[subs["sub_minute"] > conceded_minute]

    if len(subs_after) > 0:
        first_sub_minute = subs_after["sub_minute"].min()
        time_to_first_sub = first_sub_minute - conceded_minute
    else: # No substitutions after conceding
        first_sub_minute = -1
        time_to_first_sub = -1


    # 4.2 Discipline behavior (cards) -----------------------------------------------

    yellow_cards = match_rosters["yellow_card"].fillna(0)
    red_cards = match_rosters["red_card"].fillna(0)

    total_yellow_cards = yellow_cards.sum()
    total_red_cards = red_cards.sum()

    any_yellow = True if total_yellow_cards > 0 else False
    any_red = True if total_red_cards > 0 else False

    players_used = match_rosters["player_id"].nunique()

    yellow_per_player = total_yellow_cards / players_used if players_used > 0 else 0
    red_per_player = total_red_cards / players_used if players_used > 0 else 0

    # 5. Compile Features -----------------------------------------------------------

    features = {
        "match_id": match_id,
        "team": team,
        "is_home": row["is_home"],
        "league": row["league"],
        "year": row["year"],
        "match_datetime": row["match_datetime"],
        "is_comeback": row["is_comeback"],

        "subs_after_5": subs_after_5,
        "subs_after_10": subs_after_10,
        "subs_after_20": subs_after_20,
        "total_subs_after_concede": total_subs_after,
        "first_sub_minute": first_sub_minute,
        "time_to_first_sub": time_to_first_sub,

        "total_yellow_cards": total_yellow_cards,
        "total_red_cards": total_red_cards,
        "any_yellow_card": any_yellow,
        "any_red_card": any_red,
        "yellow_per_player": yellow_per_player,
        "red_per_player": red_per_player
    }

    features_list.append(features)


# 6. Convert to DataFrame and Save --------------------------------------------------

roster_features = pd.DataFrame(features_list)

# Sort by league and match date
league_order = ["EPL", "La_liga", "Serie_A", "Bundesliga", "Ligue_1"]

roster_features["league"] = pd.Categorical(
    roster_features["league"],
    categories=league_order,
    ordered=True
)

roster_features = roster_features.sort_values(by=["league", "match_datetime"])

roster_features.to_csv("data/processed/RosterFeatures.csv", index=False)

print(f"Processed {len(roster_features)} comeback team-matches")

print(
    "Average substitutions after concede:",
    roster_features["total_subs_after_concede"].mean()
)

print(
    "Average yellow cards:",
    roster_features["total_yellow_cards"].mean()
)

print("Saved data/processed/RosterFeatures.csv")