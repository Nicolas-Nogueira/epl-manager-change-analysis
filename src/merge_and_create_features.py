#Merge standings, fixtures, and manager spells into one club-season table.

import pandas as pd

from config import PROCESSED, RELEGATION_POSITIONS, season_label, standardize_club


TOTALS_FILE = PROCESSED / "epl_club_season_totals.csv"
MATCHES_FILE = PROCESSED / "epl_matches_clean.csv"
MANAGERS_FILE = PROCESSED / "manager_data_2000_2026.csv"
OUT_FILE = PROCESSED / "model_dataset.csv"

# 2019-20 finished on this date. Later matches belong to 2020-21.
COVID_SEASON_END = pd.Timestamp("2020-07-26")
CARETAKER_ROLES = {"Caretaker", "Interim", "Caretaker → permanent"}

HOME_STATS = {
    "SeasonPosHome": "position",
    "SeasonPointsHome": "points",
    "SeasonWinHome": "wins",
    "SeasonDrawHome": "draws",
    "SeasonLossHome": "losses",
    "SeasonGFHome": "goals_for",
    "SeasonGAHome": "goals_against",
    "SeasonGDHome": "goal_difference",
}

OUTPUT_COLUMNS = [
    "season",
    "team",
    "position",
    "points",
    "wins",
    "draws",
    "losses",
    "goals_for",
    "goals_against",
    "goal_difference",
    "manager_change",
    "num_manager_changes",
    "caretaker_used",
    "days_since_appointment",
    "change_before_relegation_window",
    "relegated",
]


def season_from_code(code: pd.Series) -> pd.Series:
    #0001' -> '2000-01'. The code must stay a string so leading zeros survive.
    start_year = 2000 + code.str[:2].astype(int)
    return start_year.map(season_label)


def load_standings(path) -> pd.DataFrame:
    #One row per club-season from the final table stored on each home fixture.
    raw = pd.read_csv(path, dtype={"Season": "string"})
    columns = ["Season", "HomeTeam", *HOME_STATS]
    standings = raw[columns].drop_duplicates().rename(columns=HOME_STATS)
    standings["team"] = standings["HomeTeam"].map(standardize_club)
    standings["season"] = season_from_code(standings["Season"])
    for column in HOME_STATS.values():
        standings[column] = pd.to_numeric(standings[column], errors="coerce")
    standings = standings.drop(columns=["Season", "HomeTeam"])
    return standings.sort_values(["season", "position"]).reset_index(drop=True)


def load_season_windows(path) -> pd.DataFrame:
    #First and last match date for each club-season, using the totals file's season code.
    raw = pd.read_csv(
        path,
        dtype={"Season": "string"},
        usecols=["Season", "Year", "Month", "Day", "HomeTeam", "AwayTeam"],
    )
    raw["date"] = pd.to_datetime(dict(year=raw.Year, month=raw.Month, day=raw.Day))
    home = raw[["Season", "date", "HomeTeam"]].rename(columns={"HomeTeam": "team"})
    away = raw[["Season", "date", "AwayTeam"]].rename(columns={"AwayTeam": "team"})
    fixtures = pd.concat([home, away], ignore_index=True)
    fixtures["team"] = fixtures["team"].map(standardize_club)
    fixtures["season"] = season_from_code(fixtures["Season"])
    return fixtures.groupby(["season", "team"], as_index=False).agg(
        first_match=("date", "min"),
        last_match=("date", "max"),
    )


def load_match_team_seasons(path) -> pd.DataFrame:
    #Club-seasons from the fixture file, with July 2020 games put back in 2019-20.
    matches = pd.read_csv(path, parse_dates=["date"])
    held_over = (matches["season"] == "2020-21") & (matches["date"] <= COVID_SEASON_END)
    matches.loc[held_over, "season"] = "2019-20"
    matches["home_team"] = matches["home_team"].map(standardize_club)
    matches["away_team"] = matches["away_team"].map(standardize_club)

    problems = []
    for season, group in matches.groupby("season"):
        teams = set(group["home_team"]) | set(group["away_team"])
        if len(group) != 380:
            problems.append(f"{season}: {len(group)} matches (expected 380)")
        if len(teams) != 20:
            problems.append(f"{season}: {len(teams)} teams (expected 20)")
    if problems:
        print("MATCH FILE WARNINGS")
        print("\n".join(" - " + problem for problem in problems))
    else:
        print("Match file: 380 matches and 20 teams in every season.")

    home = matches[["season", "home_team"]].rename(columns={"home_team": "team"})
    away = matches[["season", "away_team"]].rename(columns={"away_team": "team"})
    return pd.concat([home, away], ignore_index=True).drop_duplicates()


def load_managers(path) -> pd.DataFrame:
    managers = pd.read_csv(path)
    managers["club"] = managers["club"].map(standardize_club)
    managers["appointed_date"] = pd.to_datetime(managers["appointed_date"], errors="coerce")
    managers["departure_date"] = pd.to_datetime(managers["departure_date"], errors="coerce")
    return managers


def add_manager_features(club_seasons: pd.DataFrame, managers: pd.DataFrame) -> pd.DataFrame:
    """Manager-change features for each club-season.

    A change is an appointment after the club's first match and on or before its last.
    Appointments on the same day count once, so joint caretakers are a single change.
    """
    features = []
    for row in club_seasons.itertuples(index=False):
        spells = managers[managers["club"] == row.team]
        appointed = spells["appointed_date"]
        in_season = spells[(appointed > row.first_match) & (appointed <= row.last_match)]
        n_changes = int(in_season["appointed_date"].nunique())

        still_in_post = spells["departure_date"].isna() | (spells["departure_date"] >= row.first_match)
        overlap = spells[(appointed <= row.last_match) & still_in_post]
        caretaker_used = int(overlap["role"].isin(CARETAKER_ROLES).any())

        span_days = (row.last_match - row.first_match).days
        final_third_start = row.first_match + pd.Timedelta(days=int(span_days * 2 / 3))
        in_final_third = int((in_season["appointed_date"] >= final_third_start).any())

        in_post_at_end = spells["departure_date"].isna() | (spells["departure_date"] >= row.last_match)
        ending = spells[(appointed <= row.last_match) & in_post_at_end]
        days_since_appointment = pd.NA
        if len(ending):
            permanent = ending[ending["role"] == "Permanent"]
            chosen = (permanent if len(permanent) else ending).sort_values("appointed_date").iloc[-1]
            days_since_appointment = int((row.last_match - chosen["appointed_date"]).days)

        features.append({
            "season": row.season,
            "team": row.team,
            "manager_change": int(n_changes > 0),
            "num_manager_changes": n_changes,
            "caretaker_used": caretaker_used,
            "days_since_appointment": days_since_appointment,
            "change_before_relegation_window": in_final_third,
        })
    return pd.DataFrame(features)


def report(dataset: pd.DataFrame, unmatched: pd.DataFrame) -> None:
    if unmatched.empty:
        print("Every club-season matched between the totals file and the match file.")
    else:
        print("UNMATCHED CLUB-SEASONS")
        print(unmatched.sort_values(["season", "team"]).to_string(index=False))

    missing_manager = dataset.loc[
        dataset["days_since_appointment"].isna(), ["season", "team"]
    ]
    if missing_manager.empty:
        print("Every club-season has a manager in post on the last match day.")
    else:
        print("NO MANAGER ON THE LAST MATCH DAY")
        print(missing_manager.to_string(index=False))

    relegated_per_season = dataset.groupby("season")["relegated"].sum()
    off = relegated_per_season[relegated_per_season != 3]
    if off.empty:
        print("Every season has 3 relegated clubs.")
    else:
        print("Seasons without exactly 3 relegated clubs:")
        print(off.to_string())

    print(f"Saved {OUT_FILE} ({len(dataset)} club-seasons)")
    print(f"Manager changes: {int(dataset['manager_change'].sum())}")
    print(f"Relegated: {int(dataset['relegated'].sum())}")


def main():
    standings = load_standings(TOTALS_FILE)
    windows = load_season_windows(TOTALS_FILE)
    match_teams = load_match_team_seasons(MATCHES_FILE)
    managers = load_managers(MANAGERS_FILE)

    club_seasons = standings.merge(windows, on=["season", "team"], how="inner")
    compared = club_seasons.merge(match_teams, on=["season", "team"], how="outer", indicator=True)
    unmatched = compared.loc[compared["_merge"] != "both", ["season", "team", "_merge"]]
    unmatched = unmatched.rename(columns={"_merge": "found_in"})
    unmatched["found_in"] = unmatched["found_in"].map({
        "left_only": "totals only",
        "right_only": "matches only",
    })

    matched = compared.loc[compared["_merge"] == "both"].drop(columns="_merge")
    features = add_manager_features(matched, managers)
    dataset = matched.merge(features, on=["season", "team"], how="left")
    dataset["relegated"] = dataset["position"].isin(RELEGATION_POSITIONS).astype(int)
    whole_numbers = [
        "position", "points", "wins", "draws", "losses", "goals_for",
        "goals_against", "goal_difference", "manager_change",
        "num_manager_changes", "caretaker_used", "days_since_appointment",
        "change_before_relegation_window", "relegated",
    ]
    dataset[whole_numbers] = dataset[whole_numbers].astype("Int64")
    dataset = dataset[OUTPUT_COLUMNS].sort_values(["season", "position"]).reset_index(drop=True)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(OUT_FILE, index=False)
    report(dataset, unmatched)


if __name__ == "__main__":
    main()
