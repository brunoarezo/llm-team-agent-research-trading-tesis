import pandas as pd
import numpy as np

PARAM_SPACE = {
    "exp_mult": (1.5, 4.0, "float"),
    "cierre_pos": (0.5, 0.95, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "hold_max": (4, 40, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

TP_ATR_MULT = 2.0  # relación fija tp/stop dentro de la lógica de salida


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, exp_mult, cierre_pos, vol_mult, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    true_range = _true_range(df)
    media_tr = true_range.rolling(96, min_periods=96).mean().shift(1)
    media_vol = volume.rolling(96, min_periods=96).mean().shift(1)

    rango = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rango

    atr14 = true_range.rolling(14, min_periods=14).mean()

    expansion_ratio = true_range / media_tr
    volumen_ratio = volume / media_vol

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["media_tr_96"] = media_tr
    out["expansion_ratio"] = expansion_ratio
    out["close_pos"] = close_pos
    out["media_vol_96"] = media_vol
    out["volumen_ratio"] = volumen_ratio
    out["atr14"] = atr14
    out["alza"] = (close > open_).astype(float)
    return out


def generate_signals(df, exp_mult, cierre_pos, vol_mult, hold_max, stop_atr):
    ind = indicators(df, exp_mult, cierre_pos, vol_mult, hold_max, stop_atr)

    cond_expansion = ind["expansion_ratio"] > exp_mult
    cond_alza = df["close"] > df["open"]
    cond_cierre_alto = ind["close_pos"] > cierre_pos
    cond_volumen = ind["volumen_ratio"] > vol_mult

    evento = cond_expansion & cond_alza & cond_cierre_alto & cond_volumen
    evento = evento.fillna(False)

    # Entrada en la apertura de la barra siguiente al evento
    entries = evento.shift(1)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    close = df["close"].values
    atr14 = ind["atr14"].values
    entries_arr = entries.values

    exits = np.zeros(n, dtype=bool)

    hold_max_i = int(hold_max)
    in_pos = False
    entry_idx = -1
    entry_close = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            stop_level = entry_close - stop_atr * entry_atr
            tp_level = entry_close + TP_ATR_MULT * stop_atr * entry_atr

            hit_time = bars_held >= hold_max_i
            hit_stop = (not np.isnan(entry_atr)) and (close[i] < stop_level)
            hit_tp = (not np.isnan(entry_atr)) and (close[i] > tp_level)

            if hit_time or hit_stop or hit_tp:
                exits[i] = True
                in_pos = False

        if (not in_pos) and entries_arr[i]:
            valid_atr = not np.isnan(atr14[i])
            if valid_atr:
                in_pos = True
                entry_idx = i
                entry_close = close[i]
                entry_atr = atr14[i]
            else:
                entries_arr[i] = False

    entries_final = pd.Series(entries_arr, index=df.index).astype(bool)
    exits_final = pd.Series(exits, index=df.index).astype(bool)

    return entries_final, exits_final