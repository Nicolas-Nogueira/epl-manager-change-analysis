from bs4 import BeautifulSoup
from config import PROCESSED
import requests
import pandas as pd

url = 'https://goalillion.com/answers/premier-league-managers/'

page = requests.get(url)
soup = BeautifulSoup(page.text, 'html.parser')

cutoff = pd.Timestamp("2000-07-01")

rows = []
for club_info in soup.select("details.club-history-club"):
  club = club_info["data-history-club"]

  for appointment in club_info.select("li.club-history-appointment"):
    manager = appointment.select_one("a[data-history-profile]").get_text(strip=True)
    role = appointment.select_one(".club-history-role").get_text(strip=True)

    field = {}
    for label in appointment.select(".club-history-dates dt"):
      val = label.find_next_sibling("dd")
      field[label.get_text(strip=True)] = val.get_text(strip=True)

    departure = field["Left / snapshot"]
    departure_date = pd.to_datetime(departure, format="%Y-%m-%d", errors="coerce")

    if pd.notna(departure_date) and departure_date < cutoff:
      continue

    rows.append({
      "club":club,
      "manager_name": manager,
      "appointed_date": field["Appointed"],
      "departure_date": departure_date,
      "role": role,
    })

df = pd.DataFrame(rows)
PROCESSED.mkdir(parents=True, exist_ok=True)
df.to_csv(PROCESSED / "managers_list.csv", index=False)
