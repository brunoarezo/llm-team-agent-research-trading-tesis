import pandas as pd
import numpy as np

PARAM_SPACE = {
    "streak": (2, 6, "int"),
    "n_short": (5, 30, "int"),
    "n_long": (80, 250, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, streak, n_short, n_long, hold_bars):
    close = df["close"]

    sma_short = close.rolling(n_short).mean()
    sma_long = close.rolling(n_long).mean()

    down_bar = close < close.shift(1)
    down_bar = down_bar.fillna(False)

    # Conteo de barras bajistas consecutivas hasta la barra actual (sin mirar al futuro)
    group_id = (~down_bar).cumsum()
    consecutive_down = down_bar.groupby(group_id).cumsum()

    out = pd.DataFrame(index=df.index)
    out["sma_short"] = sma_short
    out["sma_long"] = sma_long
    out["consecutive_down"] = consecutive_down
    out["dist_to_short"] = close - sma_short
    out["dist_to_long"] = close - sma_long

    return out


def generate_signals(df, streak, n_short, n_long, hold_bars):
    close = df["close"]
    ind = indicators(df, streak, n_short, n_long, hold_bars)

    sma_short = ind["sma_short"]
    sma_long = ind["sma_long"]
    consecutive_down = ind["consecutive_down"]

    cond_streak = consecutive_down >= streak
    cond_below_short = close < sma_short
    cond_trend_up = close > sma_long

    raw_entry = (cond_streak & cond_below_short & cond_trend_up).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_short_vals = sma_short.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            revert = (not np.isnan(sma_short_vals[i])) and (close_vals[i] > sma_short_vals[i])
            timed_out = bars_in_trade >= hold_bars
            if revert or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits