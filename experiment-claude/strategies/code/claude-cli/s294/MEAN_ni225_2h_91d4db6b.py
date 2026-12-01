import pandas as pd
import numpy as np

PARAM_SPACE = {
    "seq_n": (2, 6, "int"),
    "vol_ratio": (0.4, 0.95, "float"),
    "vol_n": (5, 30, "int"),
    "hold_max": (3, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, seq_n, vol_ratio, vol_n, hold_max, stop_atr):
    close = df["close"]
    volume = df["volume"]
    high = df["high"]
    low = df["low"]

    # Número de barras bajistas consecutivas (cierre por debajo del anterior)
    down = (close < close.shift(1)).astype(int)
    # racha actual de barras bajistas hasta la barra actual
    down_streak = down.groupby((down != down.shift(1)).cumsum()).cumcount() + 1
    down_streak = down_streak.where(down == 1, 0)

    # media móvil de volumen (excluyendo la barra actual para no mezclar la
    # contracción con su propia referencia)
    vol_mean = volume.shift(1).rolling(vol_n, min_periods=vol_n).mean()
    vol_contraction_ratio = volume / vol_mean

    # máximo de las seq_n barras previas al cierre actual (para referencia de salida)
    prior_high = high.shift(1).rolling(seq_n, min_periods=seq_n).max()

    # ATR de 14 barras (Wilder simplificado, solo con datos pasados/actuales cerrados)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["down_streak"] = down_streak
    out["vol_contraction_ratio"] = vol_contraction_ratio
    out["prior_high"] = prior_high
    out["atr14"] = atr14
    return out


def generate_signals(df, seq_n, vol_ratio, vol_n, hold_max, stop_atr):
    ind = indicators(df, seq_n, vol_ratio, vol_n, hold_max, stop_atr)
    close = df["close"]

    down_streak = ind["down_streak"]
    vol_contraction_ratio = ind["vol_contraction_ratio"]
    prior_high = ind["prior_high"]
    atr14 = ind["atr14"]

    valid = down_streak.notna() & vol_contraction_ratio.notna() & prior_high.notna() & atr14.notna()

    entries = (
        (down_streak >= seq_n)
        & (vol_contraction_ratio < vol_ratio)
        & valid
    )

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    prior_high_arr = prior_high.to_numpy()
    atr_arr = atr14.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_high = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] > target_high
            hit_stop = close_arr[i] < stop_level
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            target_high = prior_high_arr[i]
            stop_level = entry_price - stop_atr * atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits