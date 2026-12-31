"""Features and forecasting, shared by training, the app and the tests.

Rule: a forecast for hour t may only use demand measured at t-24h or earlier.
That way the same model can predict every one of the next 24 hours.
"""
from datetime import date, timedelta

import pandas as pd

HOUR = pd.Timedelta(hours=1)


def easter(year):
    """Easter Sunday (Gregorian calendar)."""
    a, b, c = year % 19, year // 100, year % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    ell = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


def french_holidays(year):
    fixed = [(1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25)]
    # Easter Monday, Ascension, Whit Monday
    moving = [easter(year) + timedelta(days=n) for n in (1, 39, 50)]
    return {date(year, m, d) for m, d in fixed} | set(moving)


def make_features(demand):
    """demand: hourly Series with a UTC index. Gaps become empty rows, so shift(24) is always 24 hours."""
    demand = demand.asfreq("h")
    paris = demand.index.tz_convert("Europe/Paris")
    holidays = set().union(*(french_holidays(y) for y in set(paris.year)))
    known = demand.shift(24)
    return pd.DataFrame(
        {
            "hour": paris.hour,
            "weekday": paris.day_of_week,
            "day_of_year": paris.day_of_year,
            "holiday": [d in holidays for d in paris.date],
            "lag_24h": known,
            "lag_48h": demand.shift(48),
            "lag_168h": demand.shift(168),
            "mean_24h": known.rolling(24, min_periods=20).mean(),
            "mean_168h": known.rolling(168, min_periods=150).mean(),
        },
        index=demand.index,
    )


def next_24_hours(model, demand):
    """Forecast the 24 hours that follow the last measured hour."""
    future = pd.date_range(demand.index[-1] + HOUR, periods=24, freq="h")
    extended = demand.reindex(demand.index.append(future))
    features = make_features(extended).loc[future]
    return pd.Series(model.predict(features), index=future)
