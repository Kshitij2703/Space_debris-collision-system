"""
risk_score.py — compute conjunction probability scores for flagged pairs.
Score accounts for: minimum distance, whether gap is closing/opening, and time to closest approach.
Usage: python scripts/risk_score.py
"""
import numpy as np
import pandas as pd

def compute_risk_scores(conj_df):
    """
    For each unique pair, compute:
      - min_dist      : closest predicted distance (km)
      - trend         : 'closing' | 'stable' | 'diverging'
      - risk_score    : 0-100, higher = more dangerous
    """
    results = []
    for (a, b), group in conj_df.groupby(["object_A", "object_B"]):
        group = group.sort_values("time_ahead")
        dists = group["distance_km"].values
        min_dist = dists.min()

        # trend: compare first and last distance
        if len(dists) > 1:
            delta = dists[-1] - dists[0]
            if delta < -2:
                trend = "closing"
            elif delta > 2:
                trend = "diverging"
            else:
                trend = "stable"
        else:
            trend = "stable"

        # risk score formula:
        #   base: inverse distance (closer = higher risk), scaled 0-70
        #   bonus: +20 if closing, +10 if stable, +0 if diverging
        #   bonus: +10 if min_dist < 10 km
        dist_score  = max(0, 70 * (1 - min_dist / 50))   # 50km = threshold
        trend_bonus = {"closing": 20, "stable": 10, "diverging": 0}[trend]
        close_bonus = 10 if min_dist < 10 else 0
        score = min(100, round(dist_score + trend_bonus + close_bonus, 1))

        results.append({
            "object_A":    a,
            "object_B":    b,
            "min_dist_km": round(min_dist, 2),
            "trend":       trend,
            "risk_score":  score,
            "risk_level":  "CRITICAL" if score >= 80 else
                           "HIGH"     if score >= 60 else
                           "MEDIUM"   if score >= 40 else "LOW"
        })

    return pd.DataFrame(results).sort_values("risk_score", ascending=False)


def main():
    conj = pd.read_csv("data/conjunctions.csv")
    scores = compute_risk_scores(conj)

    print(scores.to_string(index=False))
    scores.to_csv("data/risk_scores.csv", index=False)
    print(f"\nSaved to data/risk_scores.csv")

    print("\nSummary:")
    print(scores["risk_level"].value_counts().to_string())

if __name__ == "__main__":
    main()
