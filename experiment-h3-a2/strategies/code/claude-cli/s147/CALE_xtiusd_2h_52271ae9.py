import pandas as pd

PARAM_SPACE = {
    "roll_start": (3, 10, "int"),
    "roll_end": (6, 15, "int"),
    "ma_trend": (15, 90, "int"),
    "hold_bars": (10, 70, "int"),
    "low_n": (5, 30, "int"),
}


def indicators(df, roll_start, roll_end, ma_trend, hold_bars, low_n):
    close = df["close"]
    low = df["low"]

    sma_close = close.rolling(window=ma_trend, min_periods=ma_trend).mean()

    day_of_month = pd.Series(df.index.day, index=df.index).astype(float)
    hour_of_day = pd.Series(df.index.hour, index=df.index).astype(float)

    lo_day = min(roll_start, roll_end)
    hi_day = max(roll_start, roll_end)

    in_roll_window = ((day_of_month >= lo_day) & (day_of_month <= hi_day)).astype(float)
    in_session = ((hour_of_day >= 13) & (hour_of_day <= 20)).astype(float)
    trend_ok = (close > sma_close).astype(float)

    min_low_prior = low.shift(1).rolling(window=low_n, min_periods=low_n).min()

    out = pd.DataFrame(index=df.index)
    out["sma_close"] = sma_close
    out["day_of_month"] = day_of_month
    out["hour_of_day"] = hour_of_day
    out["in_roll_window"] = in_roll_window
    out["in_session"] = in_session
    out["trend_ok"] = trend_ok
    out["min_low_prior"] = min_low_prior
    return out


def generate_signals(df, roll_start, roll_end, ma_trend, hold_bars, low_n):
    ind = indicators(df, roll_start, roll_end, ma_trend, hold_bars, low_n)
    close = df["close"]

    entry_condition = (
        (ind["in_roll_window"] > 0)
        & (ind["in_session"] > 0)
        & (ind["trend_ok"] > 0)
        & ind["sma_close"].notna()
    )
    entries = entry_condition.fillna(False)

    time_exit = entries.shift(hold_bars, fill_value=False)
    structural_exit = (close < ind["min_low_prior"]).fillna(False)

    exits = (time_exit | structural_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits