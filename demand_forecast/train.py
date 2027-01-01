"""Train the model on the data in PostgreSQL and score it on 2026: python -m demand_forecast.train

Split by time: train to June 2025, choose settings on July-December 2025, test once on 2026.
"""
import io
import json
import subprocess
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from demand_forecast.features import day_ahead_features, make_features
from demand_forecast.scoreboard import score_day

ROOT = Path(__file__).resolve().parents[1]
# The newest hour may be incomplete, so it is left out.
QUERY = """COPY (SELECT hour_utc, consumption_mw, rte_forecast_mw FROM demand_hourly
           WHERE hour_utc < (SELECT max(hour_utc) FROM demand_hourly)
           ORDER BY hour_utc) TO STDOUT WITH CSV HEADER"""
SETTINGS = [(300, 0.05, 31), (600, 0.05, 31), (600, 0.05, 63), (1000, 0.03, 63)]


def load():
    out = subprocess.run(
        ["docker", "compose", "exec", "-T", "db", "psql", "-U", "postgres", "-d", "power",
         "-v", "ON_ERROR_STOP=1", "-c", " ".join(QUERY.split())],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout
    data = pd.read_csv(io.StringIO(out))
    data.index = pd.to_datetime(data.pop("hour_utc"), utc=True)
    return data.asfreq("h")


def fit(features, target, max_iter, learning_rate, max_leaf_nodes):
    # early_stopping=False: its default picks a random validation set, which would mix past and future.
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=max_iter, learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes, early_stopping=False, random_state=0,
    )
    return model.fit(features[target.notna()], target.dropna())


def errors(actual, predicted):
    diff = (actual - predicted).abs()
    return {"mae_mw": round(float(diff.mean())), "mape_pct": round(float(100 * (diff / actual).mean()), 2)}


def train_day_ahead(data, settings):
    """The scoreboard's model: trained like the 24-hour one, but on what is known the evening before."""
    demand = data["consumption_mw"]
    features = day_ahead_features(demand)
    known, test = slice("2023-01-09", "2025-12-31"), slice("2026-01-01", None)
    model = fit(features[known], demand[known], *settings)
    forecast = pd.Series(model.predict(features[test]), index=demand[test].index)
    actual, rte = demand[test], data.loc[test, "rte_forecast_mw"]
    # Score whole Paris days, exactly as the live scoreboard does.
    days = forecast.groupby(forecast.index.tz_convert("Europe/Paris").date)
    results = [r for _, day in days if len(day) >= 23 and (r := score_day(day, actual, rte))]
    metrics = {
        "test_days": len(results),
        **{f"{name}_mape": round(sum(r[f"{name}_mape"] for r in results) / len(results), 2)
           for name in ["model", "rte"]},
        **{f"{name}_wins": sum(r["winner"] == name for r in results) for name in ["model", "rte", "tie"]},
    }
    joblib.dump(model, ROOT / "model" / "day_ahead.joblib", compress=3)
    (ROOT / "model" / "day_ahead_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def main():
    data = load()
    demand = data["consumption_mw"]
    features = make_features(demand)

    train = slice("2023-01-09", "2025-06-30")
    valid = slice("2025-07-01", "2025-12-31")
    test = slice("2026-01-01", None)

    scores = []
    for settings in SETTINGS:
        model = fit(features[train], demand[train], *settings)
        mae = (demand[valid] - model.predict(features[valid])).abs().mean()
        print(f"validation MAE {mae:7.0f} MW  settings {settings}")
        scores.append((mae, settings))
    best_mae, best = min(scores)

    both = slice(train.start, valid.stop)
    model = fit(features[both], demand[both], *best)

    # Score all three forecasts on exactly the same hours.
    table = pd.DataFrame(
        {
            "actual": demand[test],
            "baseline": features.loc[test, "lag_168h"],
            "model": model.predict(features[test]),
            "rte": data.loc[test, "rte_forecast_mw"],
        }
    ).dropna()
    metrics = {
        "test_from": str(table.index[0].date()),
        "test_to": str(table.index[-1].date()),
        "test_hours": len(table),
        "settings": dict(zip(["max_iter", "learning_rate", "max_leaf_nodes"], best, strict=True)),
        **{name: errors(table["actual"], table[name]) for name in ["baseline", "model", "rte"]},
    }

    folder = ROOT / "model"
    folder.mkdir(exist_ok=True)
    joblib.dump(model, folder / "model.joblib", compress=3)
    demand.tail(24 * 30).rename("consumption_mw").to_csv(folder / "snapshot.csv", index_label="hour_utc")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    train_day_ahead(data, best)


if __name__ == "__main__":
    main()
