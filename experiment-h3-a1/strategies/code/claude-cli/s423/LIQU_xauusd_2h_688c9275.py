import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_bars": (2, 6, "int"),
    "range_len": (10, 120, "int"),
    "range_pct": (0.05, 0.35, "float"),
    "vol_ratio": (0.5, 1.2, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, down_bars, range_len, range_pct, vol_ratio, hold_bars):
    close = df["close"]
    volume = df["volume"]

    # Posicion del cierre dentro del rango de las ultimas range_len barras (0=min,1=max)
    roll_max = close.rolling(range_len).max()
    roll_min = close.rolling(range_len).min()
    range_width = roll_max - roll_min
    range_pos = (close - roll_min) / range_width.replace(0, np.nan)

    # Punto medio del rango
    range_mid = (roll_max + roll_min) / 2.0

    # Conteo de cierres consecutivos a la baja (cada uno menor que el anterior)
    is_down = (close < close.shift(1)).astype(float)
    consecutive_down = is_down.copy()
    for i in range(1, down_bars):
        consecutive_down = consecutive_down * is_down.shift(i)
    down_streak = consecutive_down.fillna(0)

    # Volumen medio reciente (down_bars) vs volumen medio del rango (range_len)
    vol_recent = volume.rolling(down_bars).mean()
    vol_base = volume.rolling(range_len).mean()
    vol_dryness = vol_recent / vol_base.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["range_pos"] = range_pos
    out["range_mid"] = range_mid
    out["down_streak"] = down_streak
    out["vol_dryness"] = vol_dryness
    return out


def generate_signals(df, down_bars, range_len, range_pct, vol_ratio, hold_bars):
    close = df["close"]
    ind = indicators(df, down_bars, range_len, range_pct, vol_ratio, hold_bars)

    cond_down_streak = ind["down_streak"] >= 1
    cond_range_low = ind["range_pos"] <= range_pct
    cond_dry = ind["vol_dryness"] < vol_ratio

    entries = cond_down_streak & cond_range_low & cond_dry
    entries = entries.fillna(False)

    exit_mid = close > ind["range_mid"]
    exit_mid = exit_mid.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_mid_arr = exit_mid.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_mid_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits