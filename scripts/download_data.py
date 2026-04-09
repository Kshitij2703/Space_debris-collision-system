import os
import requests
from sgp4.api import Satrec, jday
import pandas as pd
from datetime import datetime, timezone, timedelta

# CelesTrak new GP API — active satellites + dedicated debris groups
BASE_URL = "https://celestrak.org/NORAD/elements/gp.php"
TLE_GROUPS = ["active", "cosmos-2251-debris", "iridium-33-debris", "fengyun-1c-debris"]

# How far ahead to propagate and at what resolution
PROPAGATION_HOURS = 24
STEP_MINUTES = 10


def fetch_tle_data(group):
    response = requests.get(BASE_URL, params={"GROUP": group, "FORMAT": "TLE"}, timeout=30)
    response.raise_for_status()
    return response.text


def parse_tle(tle_text):
    lines = tle_text.strip().split("\n")
    satellites = []
    for i in range(0, len(lines) - 2, 3):
        try:
            satellites.append((
                lines[i].strip(),
                lines[i + 1].strip(),
                lines[i + 2].strip()
            ))
        except IndexError:
            continue
    return satellites


def generate_positions(name, line1, line2, start_time):
    sat = Satrec.twoline2rv(line1, line2)
    data = []
    total_steps = (PROPAGATION_HOURS * 60) // STEP_MINUTES

    for step in range(total_steps):
        t = start_time + timedelta(minutes=step * STEP_MINUTES)
        jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second)
        e, r, v = sat.sgp4(jd, fr)
        if e == 0:
            data.append({
                "object": name,
                "time": t.strftime("%Y-%m-%d %H:%M:%S"),
                "x": r[0], "y": r[1], "z": r[2],
                "vx": v[0], "vy": v[1], "vz": v[2]
            })
    return data


def main():
    os.makedirs("data", exist_ok=True)
    start_time = datetime.now(timezone.utc)
    dataset = []

    for group in TLE_GROUPS:
        print(f"Fetching: {group}")
        try:
            tle_text = fetch_tle_data(group)
        except requests.RequestException as e:
            print(f"  Failed: {e}")
            continue

        satellites = parse_tle(tle_text)
        print(f"  Parsed {len(satellites)} objects")

        for name, line1, line2 in satellites:
            dataset.extend(generate_positions(name, line1, line2, start_time))

    df = pd.DataFrame(dataset)
    output_path = "data/space_debris_dataset.csv"
    df.to_csv(output_path, index=False)
    print(f"\nDone! {len(df)} rows saved to {output_path}")


if __name__ == "__main__":
    main()