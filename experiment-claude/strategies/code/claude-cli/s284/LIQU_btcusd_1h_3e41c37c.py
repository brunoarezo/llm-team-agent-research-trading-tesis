import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "rango_mult": (1.2, 3.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "pos_cierre_max": (0.15, 0.45, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, atr_n, rango_mult, vol_mult, pos_cierre_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    # ATR simplificado: media móvil del rango, usando solo barras cerradas
    # (shift(1) excluye la barra actual del propio cálculo de referencia)
    atr = rango.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()
    vol_media = volume.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    pos_en_rango = (close - low) / rango.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["vol_media"] = vol_media
    out["pos_en_rango"] = pos_en_rango
    out["rango_ratio"] = rango / atr
    out["vol_ratio"] = volume / vol_media
    out["barra_bajista"] = close < close.shift(1)

    return out


def generate_signals(df, atr_n, rango_mult, vol_mult, pos_cierre_max, hold_max):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    ind = indicators(df, atr_n, rango_mult, vol_mult, pos_cierre_max, hold_max)

    cond_rango = ind["rango_ratio"] >= rango_mult
    cond_pos = ind["pos_en_rango"] <= pos_cierre_max
    cond_bajista = ind["barra_bajista"]
    cond_vol = ind["vol_ratio"] >= vol_mult

    entry_signal = (cond_rango & cond_pos & cond_bajista & cond_vol).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_low = np.nan
    entry_rango = np.nan
    target = np.nan

    close_vals = close.values
    low_vals = low.values
    high_vals = high.values
    entry_sig_vals = entry_signal.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_vals[i] >= target
            hit_stop = close_vals[i] < entry_low
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
            continue

        if entry_sig_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_close = close_vals[i]
            entry_low = low_vals[i]
            entry_rango = high_vals[i] - low_vals[i]
            target = entry_close + 0.5 * entry_rango

    return entries, exits