import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (30, 800, "int"),
    "sesion_bars": (2, 8, "int"),
    "hold_bars": (10, 28, "int"),
    "atr_len": (10, 60, "int"),
    "atr_stop": (1.0, 7.0, "float"),
}


def indicators(df, ma_len, sesion_bars, hold_bars, atr_len, atr_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    close_sesion_ago = close.shift(sesion_bars)
    sesion_debil = close - close_sesion_ago

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sesion_debil"] = sesion_debil
    out["atr"] = atr
    out["hora"] = hora
    out["tendencia_alcista"] = (close > sma).astype(float)
    return out


def generate_signals(df, ma_len, sesion_bars, hold_bars, atr_len, atr_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    close_sesion_ago = close.shift(sesion_bars)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    hora_max = int(hora.max()) if len(hora.dropna()) > 0 else 23
    hora_cierre_real = min(16, hora_max)
    es_ultima_barra_sesion = (hora == hora_cierre_real)

    tendencia_ok = close > sma
    sesion_debil_ok = close < close_sesion_ago

    entries = (es_ultima_barra_sesion & tendencia_ok & sesion_debil_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    in_position = False
    pos_entry_i = -1
    pos_entry_price = np.nan
    atr_vals = atr.to_numpy()
    close_vals = close.to_numpy()
    entries_arr = entries.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - pos_entry_i
            stop_level = pos_entry_price - atr_stop * atr_vals[pos_entry_i] if not math.isnan(atr_vals[pos_entry_i]) else np.nan
            hit_stop = (not math.isnan(stop_level)) and (close_vals[i] <= stop_level)
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
        if (not in_position) and entries_arr[i]:
            in_position = True
            pos_entry_i = i
            pos_entry_price = close_vals[i]

    entries = entries & (~exits)

    return entries, exits