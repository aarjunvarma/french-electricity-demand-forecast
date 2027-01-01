"""Features and forecasting, shared by training, the app and the tests.

Rule: a forecast for hour t may only use demand measured at t-24h or earlier.
That way the same model can predict every one of the next 24 hours.
"""
from datetime import date, timedelta

import pandas as pd

HOUR = pd.Timedelta(hours=1)
CUTOFF_HOUR = 19  # a day-ahead forecast only sees demand measured before 19:00 Paris the day before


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


def day_ahead_features(demand):
    """Features for forecasting a whole Paris day the evening before, used for training and serving."""
    demand = demand.asfreq("h")
    days = demand.index.tz_convert("Europe/Paris").tz_localize(None).normalize()
    cutoff = (days - pd.Timedelta(days=1) + pd.Timedelta(hours=CUTOFF_HOUR)).tz_localize("Europe/Paris")
    cutoff = cutoff.tz_convert("UTC")

    def at_cutoff(series):
        return series.reindex(cutoff - HOUR).set_axis(demand.index)

    features = make_features(demand)
    features["lag_24h"] = features["lag_24h"].where(demand.index - 24 * HOUR < cutoff)
    features["mean_24h"] = at_cutoff(demand.rolling(24, min_periods=20).mean())
    features["mean_168h"] = at_cutoff(demand.rolling(168, min_periods=150).mean())
    return features


def next_24_hours(model, demand):
    """Forecast the 24 hours that follow the last measured hour."""
    future = pd.date_range(demand.index[-1] + HOUR, periods=24, freq="h")
    extended = demand.reindex(demand.index.append(future))
    features = make_features(extended).loc[future]
    return pd.Series(model.predict(features), index=future)
