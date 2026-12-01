import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (48, 192, "int"),
    "r_mult": (1.3, 3.0, "float"),
    "v_mult": (1.2, 2.5, "float"),
    "pos_cierre": (0.45, 0.75, "float"),
    "hold_max": (4, 16, "int"),
}


def indicators(df, lookback, r_mult, v_mult, pos_cierre, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango = high - low
    rango_media = rango.rolling(lookback, min_periods=lookback).mean().shift(1)
    rango_ratio = rango / rango_media

    vol_media = volume.rolling(lookback, min_periods=lookback).mean().shift(1)
    vol_ratio = volume / vol_media

    rango_seguro = rango.replace(0, np.nan)
    pos_en_rango = (close - low) / rango_seguro

    cuerpo_bajista = (close < open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rango_ratio"] = rango_ratio
    out["vol_ratio"] = vol_ratio
    out["pos_en_rango"] = pos_en_rango
    out["cuerpo_bajista"] = cuerpo_bajista
    return out


def generate_signals(df, lookback, r_mult, v_mult, pos_cierre, hold_max):
    ind = indicators(df, lookback, r_mult, v_mult, pos_cierre, hold_max)

    cond_rango = ind["rango_ratio"] > r_mult
    cond_vol = ind["vol_ratio"] > v_mult
    cond_bajista = ind["cuerpo_bajista"] > 0.5
    cond_cierre_alto = ind["pos_en_rango"] > pos_cierre

    senal = cond_rango & cond_vol & cond_bajista & cond_cierre_alto
    senal = senal.fillna(False)

    entries = senal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    signal_high = np.nan
    signal_low = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = close[i] > signal_high
            hit_stop = close[i] < signal_low
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                signal_high = np.nan
                signal_low = np.nan
                bars_held = 0

        if not in_position and entries_arr[i]:
            in_position = True
            signal_high = high[i - 1]
            signal_low = low[i - 1]
            bars_held = 0

    return entries, exits