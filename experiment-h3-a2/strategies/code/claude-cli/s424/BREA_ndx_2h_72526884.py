import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 70, "int"),
    "breakout_atr": (0.05, 1.2, "float"),
    "exit_lookback": (5, 30, "int"),
    "hold_max": (6, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, lookback, breakout_atr, exit_lookback, hold_max):
    close = df["close"]

    # Maximo de los `lookback` cierres anteriores, excluyendo la barra actual
    rolling_high = close.shift(1).rolling(window=lookback, min_periods=lookback).max()

    # ATR de 14 barras sobre rango verdadero, usando solo datos ya conocidos
    tr = _true_range(df)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # Mediana movil de ese ATR sobre las ultimas 100 barras (expansion de actividad)
    atr_median100 = atr14.rolling(window=100, min_periods=100).median()

    # Distancia de la ruptura normalizada por ATR
    breakout_distance = (close - rolling_high) / atr14

    # Minimo de los ultimos `exit_lookback` cierres, excluyendo la barra actual (para el stop de canal)
    rolling_low_exit = close.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["atr14"] = atr14
    out["atr_median100"] = atr_median100
    out["breakout_distance"] = breakout_distance
    out["rolling_low_exit"] = rolling_low_exit
    out["atr_expansion"] = atr14 - atr_median100
    return out


def generate_signals(df, lookback, breakout_atr, exit_lookback, hold_max):
    ind = indicators(df, lookback, breakout_atr, exit_lookback, hold_max)
    close = df["close"]

    cond_breakout_level = close > ind["rolling_high"]
    cond_breakout_strength = ind["breakout_distance"] > breakout_atr
    cond_vol_expansion = ind["atr14"] > ind["atr_median100"]

    valid = ind["rolling_high"].notna() & ind["atr14"].notna() & ind["atr_median100"].notna()

    entries = cond_breakout_level & cond_breakout_strength & cond_vol_expansion & valid
    entries = entries.fillna(False)

    # Salida por stop de canal: cierre cae por debajo del minimo de los ultimos exit_lookback cierres
    channel_stop = (close < ind["rolling_low_exit"]) & ind["rolling_low_exit"].notna()
    channel_stop = channel_stop.fillna(False)

    # Salida por tiempo maximo en posicion: se calcula barra a barra en funcion de la
    # distancia desde la entrada mas reciente, usando solo informacion ya conocida
    n = len(df)
    entries_arr = entries.to_numpy()
    channel_stop_arr = channel_stop.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    last_entry_idx = -1
    in_position = False
    for i in range(n):
        if in_position:
            bars_held = i - last_entry_idx
            if channel_stop_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
        if entries_arr[i] and not in_position:
            in_position = True
            last_entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits