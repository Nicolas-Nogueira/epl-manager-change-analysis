#Merge standings, fixtures, and manager spells into one club-season table.

import pandas as pd

from config import RAW, PROCESSED, RELEGATION_POSITIONS, season_label, standardize_club


def first_existing(*paths):
    #Use the first file that exists, so the script works with either project layout.
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of these files exist: " + ", ".join(str(path) for path in paths))


# The totals file holds every match plus the final table, so it gives both the standings and the match dates.
TOTALS_FILE = first_existing(RAW / "epl_club_season_totals.csv", PROCESSED / "epl_club_season_totals.csv")
RAW_TOTALS_FILE = TOTALS_FILE
MATCHES_FILE = PROCESSED / "epl_matches_clean.csv"
MANAGERS_FILE = first_existing(PROCESSED / "managers_list.csv", PROCESSED / "manager_data_2000_2026.csv")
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

STANDINGS_COLUMNS = [
    "position", "points", "wins", "draws", "losses",
    "goals_for", "goals_against", "goal_difference",
]
# A real points deduction changes the table for one or two clubs. A bad table changes most clubs.
MAX_DEDUCTION_MISMATCHES = 3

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
    #Final table for each club-season, read from the home-side table columns of the totals file.
    raw = pd.read_csv(
        path,
        usecols=["Season", "HomeTeam", *HOME_STATS],
        dtype={"Season": "string"},
    )
    raw["season"] = season_from_code(raw["Season"])
    raw["team"] = raw["HomeTeam"].map(standardize_club)
    raw = raw.rename(columns=HOME_STATS)

    columns = list(HOME_STATS.values())
    if (raw.groupby(["season", "team"])[columns].nunique() > 1).any().any():
        raise ValueError("A club's final table values change within a season.")

    standings = raw.groupby(["season", "team"], as_index=False)[columns].first()
    standings[columns] = standings[columns].astype(int)
    return standings.sort_values(["season", "position"]).reset_index(drop=True)


def table_from_matches(matches: pd.DataFrame) -> pd.DataFrame:
    #Final table built from match results. Ties are broken by goal difference, then goals scored.
    home = matches[["season", "home_team", "home_goals", "away_goals"]]
    home.columns = ["season", "team", "goals_for", "goals_against"]
    away = matches[["season", "away_team", "away_goals", "home_goals"]]
    away.columns = ["season", "team", "goals_for", "goals_against"]
    games = pd.concat([home, away], ignore_index=True)
    games["win"] = (games["goals_for"] > games["goals_against"]).astype(int)
    games["draw"] = (games["goals_for"] == games["goals_against"]).astype(int)
    games["loss"] = (games["goals_for"] < games["goals_against"]).astype(int)

    table = games.groupby(["season", "team"], as_index=False).agg(
        wins=("win", "sum"),
        draws=("draw", "sum"),
        losses=("loss", "sum"),
        goals_for=("goals_for", "sum"),
        goals_against=("goals_against", "sum"),
    )
    table["points"] = 3 * table["wins"] + table["draws"]
    table["goal_difference"] = table["goals_for"] - table["goals_against"]
    table = table.sort_values(
        ["season", "points", "goal_difference", "goals_for"],
        ascending=[True, False, False, False],
    )
    table["position"] = table.groupby("season").cumcount() + 1
    return table


def repair_standings(standings: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Rebuild a season's table from match results when the standings file disagrees with them.

    Only seasons where most clubs disagree are rebuilt, so real points deductions
    (for example Portsmouth 2009-10) stay in the standings.
    """
    from_matches = table_from_matches(matches)
    check = standings.merge(from_matches, on=["season", "team"], suffixes=("", "_matches"))
    mismatches = (check["points"] != check["points_matches"]).groupby(check["season"]).sum()
    bad_seasons = mismatches[mismatches > MAX_DEDUCTION_MISMATCHES].index.tolist()
    if not bad_seasons:
        return standings

    print("STANDINGS REPAIRED FROM MATCH RESULTS")
    for season in bad_seasons:
        print(f" - {season}: {mismatches[season]} clubs had points that disagree with the match results")
    rebuilt = from_matches[from_matches["season"].isin(bad_seasons)]
    kept = standings[~standings["season"].isin(bad_seasons)]
    repaired = pd.concat([kept, rebuilt[["season", "team", *STANDINGS_COLUMNS]]], ignore_index=True)
    return repaired.sort_values(["season", "position"]).reset_index(drop=True)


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


def load_matches(path) -> pd.DataFrame:
    #Fixture file with July 2020 games put back in 2019-20 and club names standardized.
    matches = pd.read_csv(path, parse_dates=["date"])
    held_over = (matches["season"] == "2020-21") & (matches["date"] <= COVID_SEASON_END)
    matches.loc[held_over, "season"] = "2019-20"
    matches["home_team"] = matches["home_team"].map(standardize_club)
    matches["away_team"] = matches["away_team"].map(standardize_club)
    return matches


def load_match_team_seasons(path) -> pd.DataFrame:
    #Club-seasons from the fixture file.
    matches = load_matches(path)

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


def add_manager_features(
    club_seasons: pd.DataFrame, managers: pd.DataFrame, end_col: str = "last_match"
) -> pd.DataFrame:
    """Manager-change features for each club-season.

    A change is an appointment after the club's first match and on or before its end date.
    Appointments on the same day count once, so joint caretakers are a single change.

    end_col names the date column the features are computed as of. The default,
    "last_match", gives the full-season features. Passing a snapshot date (such as the
    Gameweek 25 date) uses only appointments and departures on or before that date.
    """
    features = []
    for row in club_seasons.itertuples(index=False):
        season_end = getattr(row, end_col)
        spells = managers[managers["club"] == row.team]
        appointed = spells["appointed_date"]
        in_season = spells[(appointed > row.first_match) & (appointed <= season_end)]
        n_changes = int(in_season["appointed_date"].nunique())

        still_in_post = spells["departure_date"].isna() | (spells["departure_date"] >= row.first_match)
        overlap = spells[(appointed <= season_end) & still_in_post]
        caretaker_used = int(overlap["role"].isin(CARETAKER_ROLES).any())

        span_days = (season_end - row.first_match).days
        final_third_start = row.first_match + pd.Timedelta(days=int(span_days * 2 / 3))
        in_final_third = int((in_season["appointed_date"] >= final_third_start).any())

        in_post_at_end = spells["departure_date"].isna() | (spells["departure_date"] >= season_end)
        ending = spells[(appointed <= season_end) & in_post_at_end]
        days_since_appointment = pd.NA
        if len(ending):
            permanent = ending[ending["role"] == "Permanent"]
            chosen = (permanent if len(permanent) else ending).sort_values("appointed_date").iloc[-1]
            days_since_appointment = int((season_end - chosen["appointed_date"]).days)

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


def build_club_seasons():
    #Club-seasons found in both the totals file and the match file, with first/last match dates.
    standings = repair_standings(load_standings(TOTALS_FILE), load_matches(MATCHES_FILE))
    windows = load_season_windows(RAW_TOTALS_FILE) # use raw to match dates
    match_teams = load_match_team_seasons(MATCHES_FILE)

    club_seasons = standings.merge(windows, on=["season", "team"], how="inner")
    compared = club_seasons.merge(match_teams, on=["season", "team"], how="outer", indicator=True)
    unmatched = compared.loc[compared["_merge"] != "both", ["season", "team", "_merge"]]
    unmatched = unmatched.rename(columns={"_merge": "found_in"})
    unmatched["found_in"] = unmatched["found_in"].map({
        "left_only": "totals only",
        "right_only": "matches only",
    })

    matched = compared.loc[compared["_merge"] == "both"].drop(columns="_merge")
    return matched, unmatched


def main():
    matched, unmatched = build_club_seasons()
    managers = load_managers(MANAGERS_FILE)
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