import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.05, 2.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, rango_n, atr_n, exp_mult, vol_mult, hold_max):
    rango_n = int(rango_n)
    atr_n = int(atr_n)
    hold_max = int(hold_max)

    roll_low = df["low"].rolling(rango_n, min_periods=rango_n).min()
    roll_high = df["high"].rolling(rango_n, min_periods=rango_n).max()
    roll_range = roll_high - roll_low
    umbral_bajo = roll_low + 0.15 * roll_range
    close_pos = (df["close"] - roll_low) / roll_range.replace(0, np.nan)

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pasado = atr.shift(atr_n * 3)
    atr_expansion = atr / atr_pasado.replace(0, np.nan)

    vol_media = df["volume"].rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = df["volume"] / vol_media.replace(0, np.nan)

    sma_close = df["close"].rolling(rango_n, min_periods=rango_n).mean()

    out = pd.DataFrame(index=df.index)
    out["roll_low"] = roll_low
    out["roll_high"] = roll_high
    out["umbral_bajo"] = umbral_bajo
    out["close_pos"] = close_pos
    out["atr"] = atr
    out["atr_expansion"] = atr_expansion
    out["vol_ratio"] = vol_ratio
    out["sma_close"] = sma_close
    return out


def generate_signals(df, rango_n, atr_n, exp_mult, vol_mult, hold_max):
    rango_n = int(rango_n)
    atr_n = int(atr_n)
    hold_max = int(hold_max)

    ind = indicators(df, rango_n, atr_n, exp_mult, vol_mult, hold_max)

    cond_extremo = df["close"] < ind["umbral_bajo"]
    cond_expansion = ind["atr_expansion"] >= exp_mult
    cond_volumen = ind["vol_ratio"] >= vol_mult

    raw_entry = (cond_extremo & cond_expansion & cond_volumen).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    sma_vals = ind["sma_close"].values
    close_vals = df["close"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            sma_i = sma_vals[i]
            salir = False
            if not np.isnan(sma_i) and close_vals[i] > sma_i:
                salir = True
            elif bars_in_pos >= hold_max:
                salir = True
            if salir:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits