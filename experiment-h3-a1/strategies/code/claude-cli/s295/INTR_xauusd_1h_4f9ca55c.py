import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre_eu": (14, 17, "int"),
    "pos_cierre": (0.20, 0.45, "float"),
    "rango_mult": (1.1, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, hora_cierre_eu, pos_cierre, rango_mult, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = (high - low).replace(0, np.nan)

    close_pos = (close - low) / rango

    hour = df.index.hour
    is_close_hour = pd.Series(hour == hora_cierre_eu, index=df.index)

    # media de 20 barras del rango a esa misma hora del día (solo pasado)
    rango_same_hour = rango.where(is_close_hour)
    rango_avg_same_hour = rango_same_hour.groupby(hour).transform(
        lambda s: s.rolling(20, min_periods=5).mean().shift(1)
    )

    rango_ratio = rango / rango_avg_same_hour

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=5).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["close_pos"] = close_pos
    out["is_close_hour"] = is_close_hour.astype(float)
    out["rango_avg_same_hour"] = rango_avg_same_hour
    out["rango_ratio"] = rango_ratio
    out["atr20"] = atr20
    return out


def generate_signals(df, hora_cierre_eu, pos_cierre, rango_mult, hold_bars, stop_atr):
    ind = indicators(df, hora_cierre_eu, pos_cierre, rango_mult, hold_bars, stop_atr)

    huella_debil = ind["close_pos"] < pos_cierre
    presion = ind["rango_ratio"] >= rango_mult
    is_close_hour = ind["is_close_hour"] > 0.5

    entry_signal = (is_close_hour & huella_debil & presion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    entry_idx = np.flatnonzero(entry_signal.values)

    in_position = False
    pos_start = -1
    stop_level = np.nan
    entry_low = np.nan
    atr_vals = ind["atr20"].values

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                entries.iloc[i] = True
                in_position = True
                pos_start = i
                entry_low = low[i]
                atr = atr_vals[i]
                if np.isnan(atr):
                    atr = 0.0
                stop_level = entry_low - stop_atr * atr
        else:
            bars_held = i - pos_start
            stop_hit = close[i] < stop_level if not np.isnan(stop_level) else False
            time_exit = bars_held >= hold_bars
            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                pos_start = -1
                stop_level = np.nan
                entry_low = np.nan

    return entries, exits