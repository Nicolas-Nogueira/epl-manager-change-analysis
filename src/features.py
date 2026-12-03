#Build the two modeling datasets used to compare the Base Model and the Manager Model.
#
#Base Model    : final-season performance only (points, goal difference). Same variables as before.
#Manager Model : performance after each club's 25th league match (Gameweek 25) plus manager
#                features computed as of that same match date. Nothing after Gameweek 25 is used.
#
#Both files have the same club-seasons, in the same order, with the same target (relegated).

import pandas as pd

from config import PROCESSED, RELEGATION_POSITIONS
from merge_and_create_features import (
    MANAGERS_FILE,
    MATCHES_FILE,
    add_manager_features,
    build_club_seasons,
    load_managers,
    load_matches,
)


GAMEWEEK = 25
SUFFIX = f"gw{GAMEWEEK}"
BASE_FILE = PROCESSED / "model_dataset_base.csv"
MANAGER_FILE = PROCESSED / "model_dataset_manager.csv"

MANAGER_FEATURES = [
    "manager_change",
    "num_manager_changes",
    "caretaker_used",
    "days_since_appointment",
    "change_in_recent_window",
]

BASE_COLUMNS = ["season", "team", "points", "goal_difference", "relegated"]

# snapshot_date is kept only so the cutoff can be checked. It is not a model feature.
MANAGER_COLUMNS = [
    "season",
    "team",
    "snapshot_date",
    f"points_{SUFFIX}",
    f"goal_difference_{SUFFIX}",
    *MANAGER_FEATURES,
    "relegated",
]


def add_gameweek_snapshot(club_seasons: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    #Points and goal difference from each club's first GAMEWEEK league matches, plus the date of the last one.
    home = matches[["season", "date", "home_team", "home_goals", "away_goals"]]
    home.columns = ["season", "date", "team", "goals_for", "goals_against"]
    away = matches[["season", "date", "away_team", "away_goals", "home_goals"]]
    away.columns = ["season", "date", "team", "goals_for", "goals_against"]

    games = pd.concat([home, away], ignore_index=True)
    games = games.sort_values(["season", "team", "date"]).reset_index(drop=True)
    games["match_points"] = 3 * (games["goals_for"] > games["goals_against"]) + (
        games["goals_for"] == games["goals_against"]
    )
    games["game_number"] = games.groupby(["season", "team"]).cumcount() + 1

    first_games = games[games["game_number"] <= GAMEWEEK]
    snapshot = first_games.groupby(["season", "team"], as_index=False).agg(
        games_played=("game_number", "max"),
        snapshot_date=("date", "max"),
        points_snapshot=("match_points", "sum"),
        gf_snapshot=("goals_for", "sum"),
        ga_snapshot=("goals_against", "sum"),
    )
    snapshot[f"points_{SUFFIX}"] = snapshot["points_snapshot"]
    snapshot[f"goal_difference_{SUFFIX}"] = snapshot["gf_snapshot"] - snapshot["ga_snapshot"]

    if (snapshot["games_played"] != GAMEWEEK).any():
        raise ValueError(f"Every club-season needs {GAMEWEEK} matches by the snapshot.")

    keep = ["season", "team", "snapshot_date", f"points_{SUFFIX}", f"goal_difference_{SUFFIX}"]
    merged = club_seasons.merge(snapshot[keep], on=["season", "team"], how="left")
    if merged["snapshot_date"].isna().any():
        raise ValueError("Some club-seasons have no Gameweek snapshot.")
    return merged


def check_no_lookahead(club_seasons: pd.DataFrame, managers: pd.DataFrame, features: pd.DataFrame) -> None:
    """Recompute the manager features after deleting everything dated after the snapshot.

    If the features use any information from after Gameweek 25, they will change.
    """
    for row in club_seasons.itertuples(index=False):
        cutoff = row.snapshot_date
        trimmed = managers[managers["appointed_date"] <= cutoff].copy()
        left_later = trimmed["departure_date"] > cutoff
        trimmed.loc[left_later, "departure_date"] = pd.NaT  # a later departure is not known yet

        one_row = club_seasons[
            (club_seasons["season"] == row.season) & (club_seasons["team"] == row.team)
        ]
        again = add_manager_features(one_row, trimmed, end_col="snapshot_date").iloc[0]
        saved = features[(features["season"] == row.season) & (features["team"] == row.team)].iloc[0]

        for column in ["manager_change", "num_manager_changes", "caretaker_used",
                       "days_since_appointment", "change_before_relegation_window"]:
            if again[column] != saved[column]:
                raise ValueError(f"Look-ahead found: {row.season} {row.team} {column}")
    print(f"No look-ahead: manager features are unchanged when everything after Gameweek {GAMEWEEK} is removed.")


def check_same_rows(base: pd.DataFrame, manager: pd.DataFrame) -> None:
    #The two models can only be compared fairly on identical club-seasons and the same target.
    same_keys = base[["season", "team"]].equals(manager[["season", "team"]])
    same_target = base["relegated"].equals(manager["relegated"])
    if not (same_keys and same_target):
        raise ValueError("Base and Manager datasets must have the same club-seasons and target.")
    print(f"Both datasets: {len(base)} identical club-seasons, same relegated target.")


def main():
    club_seasons, _ = build_club_seasons()
    matches = load_matches(MATCHES_FILE)
    managers = load_managers(MANAGERS_FILE)

    club_seasons = club_seasons.sort_values(["season", "position"]).reset_index(drop=True)
    club_seasons["relegated"] = club_seasons["position"].isin(RELEGATION_POSITIONS).astype(int)
    club_seasons = add_gameweek_snapshot(club_seasons, matches)

    # Same function as the full-season features, but computed as of the snapshot date.
    features = add_manager_features(club_seasons, managers, end_col="snapshot_date")
    check_no_lookahead(club_seasons, managers, features)
    features = features.rename(columns={"change_before_relegation_window": "change_in_recent_window"})

    base = club_seasons[BASE_COLUMNS].copy()
    manager = club_seasons.merge(features, on=["season", "team"], how="left")[MANAGER_COLUMNS].copy()

    if manager["days_since_appointment"].isna().any():
        raise ValueError(f"A club had no manager in post at Gameweek {GAMEWEEK}.")
    if (manager[f"points_{SUFFIX}"] > base["points"]).any():
        raise ValueError("Gameweek points cannot exceed final points.")

    whole_numbers = [column for column in base.columns if column not in ("season", "team")]
    base[whole_numbers] = base[whole_numbers].astype("Int64")
    whole_numbers = [column for column in manager.columns if column not in ("season", "team", "snapshot_date")]
    manager[whole_numbers] = manager[whole_numbers].astype("Int64")

    check_same_rows(base, manager)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    base.to_csv(BASE_FILE, index=False)
    manager.to_csv(MANAGER_FILE, index=False)
    print(f"Saved {BASE_FILE} ({base.shape[0]} rows, {base.shape[1]} columns)")
    print(f"Saved {MANAGER_FILE} ({manager.shape[0]} rows, {manager.shape[1]} columns)")
    print(f"Relegated: {int(base['relegated'].sum())}")
    print(f"Clubs with a manager change by Gameweek {GAMEWEEK}: {int(manager['manager_change'].sum())}")


if __name__ == "__main__":
    main()
