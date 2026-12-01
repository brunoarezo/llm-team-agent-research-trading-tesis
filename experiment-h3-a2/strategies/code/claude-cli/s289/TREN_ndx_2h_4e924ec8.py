import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_trend": (100, 300, "int"),
    "hi_n": (10, 60, "int"),
    "pull_min": (0.5, 4.0, "float"),
    "pull_max": (3.0, 10.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, sma_trend, hi_n, pull_min, pull_max, hold_max):
    close = df["close"]

    trend_ma = close.rolling(window=sma_trend, min_periods=sma_trend).mean()

    # Máximo de cierre de las últimas hi_n barras CERRADAS (excluye la barra actual)
    rolling_high = close.shift(1).rolling(window=hi_n, min_periods=hi_n).max()

    pullback_pct = (rolling_high - close) / rolling_high * 100.0

    uptrend = close > trend_ma
    tick_up = close > close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["rolling_high"] = rolling_high
    out["pullback_pct"] = pullback_pct
    out["uptrend"] = uptrend
    out["tick_up"] = tick_up

    return out


def generate_signals(df, sma_trend, hi_n, pull_min, pull_max, hold_max):
    close = df["close"]
    ind = indicators(df, sma_trend, hi_n, pull_min, pull_max, hold_max)

    trend_ma = ind["trend_ma"]
    rolling_high = ind["rolling_high"]
    pullback_pct = ind["pullback_pct"]
    uptrend = ind["uptrend"]
    tick_up = ind["tick_up"]

    valid = trend_ma.notna() & rolling_high.notna()

    pullback_in_range = (pullback_pct >= pull_min) & (pullback_pct <= pull_max)

    entries = valid & uptrend & pullback_in_range & tick_up
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_target = np.nan  # rolling_high registrado en el momento de la entrada

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    rolling_high_arr = rolling_high.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = (
                not np.isnan(entry_target) and close_arr[i] > entry_target
            )
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_target = np.nan
                continue

        if entries_arr[i] and not in_position:
            in_position = True
            bars_held = 0
            entry_target = rolling_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits