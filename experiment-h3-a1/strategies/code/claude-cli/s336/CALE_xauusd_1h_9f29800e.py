import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (12, 18, "int"),
    "hora_fin": (18, 23, "int"),
    "k_caida": (0.2, 2.0, "float"),
    "ma_len": (50, 300, "int"),
    "hold_bars": (10, 80, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, hora_ini, hora_fin, k_caida, ma_len, hold_bars):
    atr_len = 14
    atr = _atr(df, atr_len)
    ma = df["close"].rolling(ma_len, min_periods=ma_len).mean()

    is_friday = df.index.dayofweek == 4
    is_thursday = df.index.dayofweek == 3
    hour = df.index.hour

    # último cierre de la última barra del jueves, propagado hacia adelante
    thursday_close = df["close"].where(is_thursday)
    thursday_close = thursday_close.ffill()
    # solo válido dentro del viernes (evita usar el jueves de otra semana antes de que exista jueves)
    thursday_close = thursday_close.where(is_friday | is_thursday)

    caida = thursday_close - df["close"]
    caida_umbral = k_caida * atr

    in_window = is_friday & (hour >= hora_ini) & (hour <= hora_fin)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["thursday_close"] = thursday_close
    out["caida"] = caida
    out["caida_umbral"] = caida_umbral
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, hora_ini, hora_fin, k_caida, ma_len, hold_bars):
    atr_len = 14
    stop_atr = 1.5

    ind = indicators(df, hora_ini, hora_fin, k_caida, ma_len, hold_bars)

    cond_window = ind["in_window"] > 0
    cond_caida = ind["caida"] >= ind["caida_umbral"]
    cond_trend = df["close"] > ind["ma"]

    valid = ind["atr"].notna() & ind["thursday_close"].notna() & ind["ma"].notna()

    entries = cond_window & cond_caida & cond_trend & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    thursday_close = ind["thursday_close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    entries_arr = entries.to_numpy()

    in_pos = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            recovered = (not np.isnan(thursday_close[i])) and close[i] >= thursday_close[i]
            stopped = (not np.isnan(atr_vals[entry_idx])) and close[i] <= entry_price - stop_atr * atr_vals[entry_idx]
            timed_out = bars_held >= hold_bars
            if recovered or stopped or timed_out:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1
                entry_price = np.nan
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_idx = i
            entry_price = close[i]

    return entries, exits