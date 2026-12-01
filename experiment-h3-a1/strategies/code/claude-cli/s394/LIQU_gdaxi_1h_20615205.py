import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_barras": (10, 40, "int"),
    "pos_umbral": (0.05, 0.30, "float"),
    "ret_barras": (2, 10, "int"),
    "mult_vol": (0.8, 2.0, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, rango_barras, pos_umbral, ret_barras, mult_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    roll_min = low.rolling(window=rango_barras, min_periods=rango_barras).min()
    roll_max = high.rolling(window=rango_barras, min_periods=rango_barras).max()
    rango = roll_max - roll_min

    pos_en_rango = (close - roll_min) / rango.replace(0, np.nan)

    ret_acumulado = close.pct_change(periods=ret_barras)

    vol_mediana = volume.rolling(window=50, min_periods=50).median()
    ratio_volumen = volume / vol_mediana.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["pos_en_rango"] = pos_en_rango
    out["ret_acumulado"] = ret_acumulado
    out["ratio_volumen"] = ratio_volumen
    out["rango"] = rango
    return out


def generate_signals(df, rango_barras, pos_umbral, ret_barras, mult_vol, hold_bars):
    ind = indicators(df, rango_barras, pos_umbral, ret_barras, mult_vol, hold_bars)

    pos_en_rango = ind["pos_en_rango"]
    ret_acumulado = ind["ret_acumulado"]
    ratio_volumen = ind["ratio_volumen"]

    cond_pos = pos_en_rango <= pos_umbral
    cond_ret = ret_acumulado < 0
    cond_vol = ratio_volumen > mult_vol

    entries = (cond_pos & cond_ret & cond_vol).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)
    entry_idx = np.where(entries.values)[0]
    exits = pd.Series(False, index=df.index)

    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits