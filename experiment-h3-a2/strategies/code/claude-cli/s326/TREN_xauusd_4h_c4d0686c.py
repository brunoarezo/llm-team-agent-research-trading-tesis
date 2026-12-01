import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 5, "int"),
    "ma_largo": (100, 300, "int"),
    "ma_corto": (10, 60, "int"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, n_down, ma_largo, ma_corto, hold_max):
    close = df["close"]

    ma_largo_s = close.rolling(ma_largo, min_periods=ma_largo).mean()
    ma_corto_s = close.rolling(ma_corto, min_periods=ma_corto).mean()

    diff = close.diff()
    down_bar = diff < 0

    # cuenta de cierres consecutivos a la baja terminando en la barra actual
    down_streak = down_bar.groupby((~down_bar).cumsum()).cumcount()
    down_streak = down_streak.where(down_bar, 0).astype(float)
    down_streak[diff.isna()] = np.nan

    regime_up = close > ma_largo_s
    pullback = close < ma_corto_s

    out = pd.DataFrame(index=df.index)
    out["ma_largo"] = ma_largo_s
    out["ma_corto"] = ma_corto_s
    out["down_streak"] = down_streak
    out["regime_up"] = regime_up.astype(float)
    out["pullback"] = pullback.astype(float)
    return out


def generate_signals(df, n_down, ma_largo, ma_corto, hold_max):
    ind = indicators(df, n_down, ma_largo, ma_corto, hold_max)

    trigger = (
        (ind["down_streak"] >= n_down)
        & (ind["regime_up"] == 1.0)
        & (ind["pullback"] == 1.0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    ma_corto_s = ind["ma_corto"]

    in_position = False
    bars_in_position = 0

    trigger_vals = trigger.values
    close_vals = close.values
    ma_vals = ma_corto_s.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    pending_entry = False

    for i in range(n):
        if pending_entry:
            entries_arr[i] = True
            in_position = True
            bars_in_position = 0
            pending_entry = False
        elif in_position:
            bars_in_position += 1
            cross_up = (
                not np.isnan(ma_vals[i])
                and close_vals[i] > ma_vals[i]
                and (i == 0 or np.isnan(ma_vals[i - 1]) or close_vals[i - 1] <= ma_vals[i - 1])
            )
            timeout = bars_in_position >= hold_max
            if cross_up or timeout:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if trigger_vals[i]:
                pending_entry = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits