import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_dev": (0.5, 3.0, "float"),
    "stop_k": (1.0, 4.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def _session_ref(df):
    # ref = cierre de la ultima barra cuyo cierre cae entre las 15:00 y 16:00 UTC
    # (fin de sesion de contado del dia anterior). Solo usa barras cerradas hasta t.
    hours = df.index.hour
    is_ref_bar = (hours >= 15) & (hours < 16)
    ref_close = df["close"].where(is_ref_bar)
    ref = ref_close.ffill()
    return ref


def indicators(df, atr_n, k_dev, stop_k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_n)
    ref = _session_ref(df)

    hours = df.index.hour
    is_overnight = (hours >= 20) | (hours < 7)

    deviation = close - ref
    dev_in_atr = deviation / atr.replace(0, np.nan)

    close_range_pos = (close - low) / (high - low + 1e-9)
    not_extending = (close >= close.shift(1)) | (close_range_pos > 0.5)

    oversold = close < (ref - k_dev * atr)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ref"] = ref
    out["deviation"] = deviation
    out["dev_in_atr"] = dev_in_atr
    out["close_range_pos"] = close_range_pos
    out["not_extending"] = not_extending.astype(float)
    out["oversold"] = oversold.astype(float)
    out["is_overnight"] = is_overnight.astype(float)
    return out


def generate_signals(df, atr_n, k_dev, stop_k, hold_bars):
    close = df["close"]
    ind = indicators(df, atr_n, k_dev, stop_k, hold_bars)

    atr = ind["atr"]
    ref = ind["ref"]

    hours = df.index.hour
    is_overnight = (hours >= 20) | (hours < 7)

    oversold = close < (ref - k_dev * atr)
    close_range_pos = (close - df["low"]) / (df["high"] - df["low"] + 1e-9)
    not_extending = (close >= close.shift(1)) | (close_range_pos > 0.5)

    valid = atr.notna() & ref.notna()

    raw_entry = is_overnight & oversold & not_extending & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    close_vals = close.values
    ref_vals = ref.values
    atr_vals = atr.values
    hour_vals = hours
    raw_entry_vals = raw_entry.values

    n = len(df)
    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]
            r = ref_vals[i]
            h = hour_vals[i]

            exit_signal = False

            # salida por cierre de desviacion
            if not math.isnan(r) and c >= r:
                exit_signal = True

            # salida por tiempo maximo
            if bars_held >= hold_bars:
                exit_signal = True

            # stop de perdida
            if not math.isnan(entry_atr) and c < entry_price - stop_k * entry_atr:
                exit_signal = True

            # salida forzada tras mediodia UTC (no mantener mas alla de media sesion)
            if h >= 12 and h < 20:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    return entries, exits