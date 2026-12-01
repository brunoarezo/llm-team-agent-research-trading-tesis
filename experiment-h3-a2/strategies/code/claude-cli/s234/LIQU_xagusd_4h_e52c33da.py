import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_down": (2, 8, "int"),
    "vol_pct": (5.0, 50.0, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def _down_streak(down_flags):
    # Racha de barras consecutivas con cierre < apertura, sin usar info futura.
    n = len(down_flags)
    out = np.zeros(n, dtype=int)
    c = 0
    for i in range(n):
        c = c + 1 if down_flags[i] else 0
        out[i] = c
    return out


def _pct_rank_last(arr):
    # Percentil (0-100) del último valor de la ventana respecto al resto de la ventana.
    arr = np.asarray(arr, dtype=float)
    last = arr[-1]
    return 100.0 * np.mean(arr <= last)


def indicators(df, n_down, vol_pct, ma_n, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    down_flag = (close < open_).to_numpy()
    down_streak = pd.Series(_down_streak(down_flag), index=df.index)

    vol_percentile = volume.rolling(window=100, min_periods=20).apply(
        _pct_rank_last, raw=True
    )

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    close_minus_ma = close - ma

    out = pd.DataFrame(
        {
            "down_streak": down_streak,
            "vol_percentile": vol_percentile,
            "ma": ma,
            "close_minus_ma": close_minus_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_down, vol_pct, ma_n, hold_max):
    ind = indicators(df, n_down, vol_pct, ma_n, hold_max)
    close = df["close"]

    entry_cond = (
        (ind["down_streak"] >= n_down)
        & (ind["vol_percentile"] <= vol_pct)
        & (close < ind["ma"])
    )
    entry_cond = entry_cond.fillna(False)

    exit_recover = (close >= ind["ma"]).fillna(False)

    entry_arr = entry_cond.to_numpy()
    exit_arr = exit_recover.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s