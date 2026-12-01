import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (30, 100, "int"),
    "pull_k": (0.3, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_fast, ma_slow, pull_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma_fast_line = close.rolling(ma_fast).mean()
    ma_slow_line = close.rolling(ma_slow).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_fast = tr.rolling(ma_fast).mean()

    dist_to_fast = close - ma_fast_line
    donchian_high_prior = high.rolling(ma_fast).max().shift(1)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "ma_fast": ma_fast_line,
            "ma_slow": ma_slow_line,
            "atr_fast": atr_fast,
            "dist_to_fast": dist_to_fast,
            "donchian_high_prior": donchian_high_prior,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_fast, ma_slow, pull_k, hold_max):
    ind = indicators(df, ma_fast, ma_slow, pull_k, hold_max)
    close = df["close"]

    trend_intact = (ind["ma_fast"] > ind["ma_slow"]) & (close > ind["ma_slow"])
    near_above = (close >= ind["ma_fast"]) & (
        ind["dist_to_fast"] < pull_k * ind["atr_fast"]
    )
    below_fast_above_slow = (close < ind["ma_fast"]) & (close > ind["ma_slow"])
    pullback = near_above | below_fast_above_slow

    # Ventana horaria de la sesion de Tokio en UTC (~09:00-17:00 JST, sin DST)
    tokyo_session = ind["hour"].between(0, 8)

    raw_signal = (trend_intact & pullback & tokyo_session).fillna(False)

    close_vals = close.values
    donchian_vals = ind["donchian_high_prior"].values
    slow_vals = ind["ma_slow"].values
    raw_vals = raw_signal.values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_target = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1

            target_hit = (not np.isnan(entry_target)) and close_vals[i] > entry_target
            trend_broken = (not np.isnan(slow_vals[i])) and close_vals[i] < slow_vals[i]
            time_exit = bars_in_trade >= hold_max

            if target_hit or trend_broken or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_target = np.nan
        else:
            if raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_target = donchian_vals[i]

    return entries, exits