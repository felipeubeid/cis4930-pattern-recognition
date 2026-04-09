"""
find_comebacks.py

This script identifies comeback situations in soccer matches based on event-level 
shot data and match-level final scores. A comeback is defined as a situation where a 
team concedes the first goal and later finished the match with a draw or a win.

Input:
- Shots.csv (event-level shot data)
- MatchData.csv (match-level final scores)

Output:
- Comebacks.csv (team-match level labels)
"""

import pandas as pd

# 1. Load raw data ------------------------------------------------------------------

shots = pd.read_csv("data/raw/Shots.csv")
matches = pd.read_csv("data/raw/MatchData.csv")

# 2. Find goal events ---------------------------------------------------------------

goals = shots[shots["result"] == "Goal"].copy()

# 3. Find first and last goal mintue in each match ----------------------------------

# We group by match_id and team_id to find the earliest minute a goal was 
# scored for each team in each match.The reset_index is used to convert the resulting 
# Series back into a DataFrame, rename column to "first_goal_minute" for clarity

first_goals = (
    goals.groupby(["match_id", "h_a"])["minute"]
    .min()
    .reset_index(name="first_goal_minute")
)

last_goal_minute = (
    goals.groupby("match_id")["minute"]
    .max()
    .reset_index(name="last_goal_minute")
)

# 4. Build team–match level table ---------------------------------------------------

# Each match is expanded so that both the home and away teams
# appear as separate rows

# Rename columns
home_df = matches.rename(
    columns={
        "home_team": "team",
        "away_team": "opponent",
        "home_goals": "team_goals",
        "away_goals": "opp_goals",
    }
)
home_df["is_home"] = True

away_df = matches.rename(
    columns={
        "away_team": "team",
        "home_team": "opponent",
        "away_goals": "team_goals",
        "home_goals": "opp_goals",
    }
)
away_df["is_home"] = False

# Combine home and away dataframes to get a team-match level dataset
teams_matches = pd.concat([home_df, away_df], ignore_index=True)

# 5. Attach first-goal timing -------------------------------------------------------

# Map home/away status to h_a labels so we can merge with first_goals
teams_matches["h_a"] = teams_matches["is_home"].map({True: "h", False: "a"})
teams_matches["opp_h_a"] = teams_matches["is_home"].map({True: "a", False: "h"})

# Team's first goal
# Merge on match_id and h_a to get the first goal minute for the team
# Use a left join to keep all team-match rows, even those without goals

teams_matches = teams_matches.merge(
    first_goals.rename(
        columns={"first_goal_minute": "team_first_goal_minute"}
    ),
    on=["match_id", "h_a"],
    how="left"
)

# Opponent's first goal
# Merge on match_id and opp_h_a to get the first goal minute for the opponent

teams_matches = teams_matches.merge(
    first_goals.rename(
        columns={
            "h_a": "opp_h_a",
            "first_goal_minute": "opp_first_goal_minute",
        }
    ),
    on=["match_id", "opp_h_a"],
    how="left"
)

# 6. Handle matches with no goals ---------------------------------------------------

# If both team_first_goal_minute and opp_first_goal_minute are NaN, 
# it means no goals were scored in the match

teams_matches["no_goals_scored"] = (
    teams_matches["team_first_goal_minute"].isna()
    & teams_matches["opp_first_goal_minute"].isna()
)

# 7. Determine whether team conceded first ------------------------------------------

# A team is considered to have conceded first if:
# - At least one goal was scored in the match
# - The opponent scored before the team

teams_matches["conceded_first"] = (
    teams_matches["opp_first_goal_minute"].notna()
    & (
        teams_matches["team_first_goal_minute"].isna()
        | (
            teams_matches["opp_first_goal_minute"]
            < teams_matches["team_first_goal_minute"]
        )
    )
)

# Record the minute of the first conceded goal for teams that conceded first
teams_matches["conceded_first_minute"] = teams_matches["opp_first_goal_minute"].where(
    teams_matches["conceded_first"]
)

# 8. Define comeback success --------------------------------------------------------

# A comeback is successful if:
# - The team conceded first
# - The team finished with a draw or a win

teams_matches["is_comeback"] = (
    teams_matches["conceded_first"]
    & (teams_matches["team_goals"] >= teams_matches["opp_goals"])
    & (teams_matches["team_goals"] > 0)
)

# 9. Save processed labels ----------------------------------------------------------

league_order = ["EPL", "La_liga", "Serie_A", "Bundesliga", "Ligue_1"]

# Keep ALL teams that conceded first (both successful and failed comebacks)
comeback_situations = teams_matches[teams_matches["conceded_first"]].copy()

# Set league as a categorical variable with a specified order
comeback_situations["league"] = pd.Categorical(
    comeback_situations["league"],
    categories=league_order,
    ordered=True
)

comeback_situations = comeback_situations.sort_values(by=["league", "match_datetime"])

output_cols = [
    "match_id",
    "team",
    "opponent",
    "is_home",
    "team_goals",
    "opp_goals",
    "conceded_first",
    "conceded_first_minute",
    "is_comeback",
    "league",
    "year",
    "match_datetime",
]

comeback_situations[output_cols].to_csv("data/processed/Comebacks.csv",index=False)

# 10. Print summary statistics ------------------------------------------------------

total_team_matches = len(teams_matches)
total_conceded = teams_matches["conceded_first"].sum()
total_comebacks = teams_matches["is_comeback"].sum()

print(f"Total team-matches: {total_team_matches}")
print(f"Teams that conceded first: {total_conceded}")
print(f"Successful comebacks: {total_comebacks}")
print(f"Overall comeback rate: {total_comebacks / total_conceded:.3f}")
print("Saved data/processed/Comebacks.csv")

print("Comeback rate by league:")
print(
    comeback_situations.groupby("league")["is_comeback"].agg(["mean", "count"]).sort_values(by="mean", ascending=False)
)

print("Comeback rate at home vs away:")
print(
    comeback_situations.groupby("is_home")["is_comeback"].agg(["mean", "count"]).sort_values(by="mean", ascending=False)
)

print("Comeback rate by year:")
print(
    comeback_situations.groupby("year")["is_comeback"].agg(["mean", "count"]).sort_values(by="year")
)

print(comeback_situations.isna().sum())


print(
    "Matches where goals missing in event data:",
    len(
        comeback_situations[
            comeback_situations["team_goals"] > 0
        ][
            comeback_situations["team_first_goal_minute"].isna()
        ]
    )
)