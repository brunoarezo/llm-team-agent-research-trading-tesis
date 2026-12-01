import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_win": (5, 30, "int"),
    "range_ratio": (0.2, 1.2, "float"),
    "asia_end_hour": (5, 9, "int"),
    "session_end_hour": (15, 19, "int"),
}


def indicators(df, atr_win, range_ratio, asia_end_hour, session_end_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hours = df.index.hour
    day = df.index.normalize()

    is_asia = pd.Series(hours < asia_end_hour, index=df.index)
    is_european = pd.Series(
        (hours >= asia_end_hour) & (hours < session_end_hour), index=df.index
    )

    # --- ATR diario, usando SOLO días anteriores (shift de 1 día) ---
    daily = df[["high", "low", "close"]].resample("1D").agg(
        {"high": "max", "low": "min", "close": "last"}
    )
    daily_prev_close = daily["close"].shift(1)
    daily_tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - daily_prev_close).abs(),
            (daily["low"] - daily_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily_atr = daily_tr.rolling(atr_win, min_periods=atr_win).mean()
    # se usa el ATR calculado hasta el dia anterior: nunca mira el dia en curso
    daily_atr_prev = daily_atr.shift(1)
    atr = pd.Series(daily_atr_prev.reindex(day).to_numpy(), index=df.index)

    # --- Rango asiatico calculado de forma acumulativa (solo pasado dentro del dia) ---
    high_in_asia = high.where(is_asia)
    low_in_asia = low.where(is_asia)

    cum_high_asia = high_in_asia.groupby(day).cummax()
    cum_low_asia = low_in_asia.groupby(day).cummin()

    # una vez terminada la sesion asiatica, el valor queda fijo (ffill = solo pasado)
    high_asia = cum_high_asia.groupby(day).ffill()
    low_asia = cum_low_asia.groupby(day).ffill()

    mid_asia = (high_asia + low_asia) / 2.0
    asia_range = high_asia - low_asia

    range_valid = (asia_range < (range_ratio * atr)).astype(float)
    range_valid = range_valid.where(asia_range.notna() & atr.notna(), 0.0)

    out = pd.DataFrame(
        {
            "atr": atr,
            "high_asia": high_asia,
            "low_asia": low_asia,
            "mid_asia": mid_asia,
            "asia_range": asia_range,
            "range_valid": range_valid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_win, range_ratio, asia_end_hour, session_end_hour):
    ind = indicators(df, atr_win, range_ratio, asia_end_hour, session_end_hour)

    close = df["close"]
    hours = df.index.hour

    high_asia = ind["high_asia"]
    mid_asia = ind["mid_asia"]
    range_valid = ind["range_valid"] > 0.5

    in_european_window = (hours >= asia_end_hour) & (hours < session_end_hour)

    prev_close = close.shift(1)
    breakout_cross = (close > high_asia) & (prev_close <= high_asia)

    entries = (
        breakout_cross
        & in_european_window
        & range_valid
        & high_asia.notna()
    )
    entries = entries.fillna(False)

    session_close = hours >= session_end_hour
    invalidation = (close < mid_asia) & (hours >= asia_end_hour) & mid_asia.notna()

    exits = session_close | invalidation
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)