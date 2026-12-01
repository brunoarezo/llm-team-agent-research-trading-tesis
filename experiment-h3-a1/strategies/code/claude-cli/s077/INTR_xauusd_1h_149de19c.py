import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 4, "int"),
    "k": (3, 10, "int"),
    "umbral_sobreext": (0.2, 1.2, "float"),
    "hold_bars": (4, 14, "int"),
    "stop_atr": (0.8, 2.5, "float"),
}


def _atr(df, periodo=24):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=periodo, min_periods=periodo).mean()


def indicators(df, hora_entrada, k, umbral_sobreext, hold_bars, stop_atr):
    atr24 = _atr(df, 24)
    ret_k = df["close"] - df["close"].shift(k)
    umbral = umbral_sobreext * atr24
    hora = df.index.hour
    dow = df.index.dayofweek

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr24
    out["ret_k"] = ret_k
    out["umbral_sobreext_val"] = umbral
    out["hora"] = hora
    out["dow"] = dow
    return out


def generate_signals(df, hora_entrada, k, umbral_sobreext, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, k, umbral_sobreext, hold_bars, stop_atr)

    n = len(df)
    idx = df.index

    es_hora_entrada = (ind["hora"] == hora_entrada)
    no_finde = (ind["dow"] <= 4)
    no_sobreextendido = ind["ret_k"] < ind["umbral_sobreext_val"]

    entries_cond = es_hora_entrada & no_finde & no_sobreextendido & ind["atr24"].notna() & ind["ret_k"].notna()

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close = df["close"].values
    atr_vals = ind["atr24"].values
    entries_cond_vals = entries_cond.values

    in_position = False
    entry_price = 0.0
    entry_pos = -1

    for i in range(n):
        if not in_position:
            if entries_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                entry_pos = i
        else:
            bars_elapsed = i - entry_pos
            stop_level = entry_price - stop_atr * atr_vals[entry_pos]
            hit_stop = close[i] < stop_level
            hit_time = bars_elapsed >= hold_bars

            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                entry_pos = -1

    return entries, exits