import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "k_atr": (0.3, 3.0, "float"),
    "vol_lb": (10, 60, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_down, k_atr, vol_lb, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=14, min_periods=14).mean()

    # racha de cierres consecutivos por debajo del cierre previo (barras ya cerradas)
    down_close = (close < prev_close).astype(float)
    down_streak_count = down_close.rolling(window=n_down, min_periods=n_down).sum()

    # caida acumulada a lo largo del tramo de n_down barras
    close_drop_n = close.shift(n_down) - close
    drop_threshold = k_atr * atr

    # mediana de tics de las vol_lb barras previas a la actual (sin incluirla), como referencia
    vol_median = volume.shift(1).rolling(window=vol_lb, min_periods=vol_lb).median()

    # maximo del posible tramo bajista de n_down barras (usado tambien como nivel de salida)
    rolling_high_n = high.rolling(window=n_down, min_periods=n_down).max()

    out = pd.DataFrame(
        {
            "atr": atr,
            "down_streak_count": down_streak_count,
            "close_drop_n": close_drop_n,
            "drop_threshold": drop_threshold,
            "volume_median_ref": vol_median,
            "rolling_high_n": rolling_high_n,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_down, k_atr, vol_lb, hold_max):
    ind = indicators(df, n_down, k_atr, vol_lb, hold_max)

    raw_entry = (
        (ind["down_streak_count"] >= n_down)
        & (ind["close_drop_n"] > ind["drop_threshold"])
        & (df["volume"] < ind["volume_median_ref"])
    ).fillna(False)

    closes = df["close"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()
    downleg_high_arr = ind["rolling_high_n"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    downleg_high = np.nan

    for t in range(n):
        if not in_position:
            if raw_entry_arr[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
                downleg_high = downleg_high_arr[t]
        else:
            bars_held = t - entry_idx
            breakout = (not np.isnan(downleg_high)) and (closes[t] > downleg_high)
            if breakout or bars_held >= hold_max:
                exits[t] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits