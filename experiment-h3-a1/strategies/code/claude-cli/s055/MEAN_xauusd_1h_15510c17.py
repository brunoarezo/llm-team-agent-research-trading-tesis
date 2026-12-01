import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_lookback": (3, 15, "int"),
    "z_threshold": (0.75, 3.0, "float"),
    "vol_ratio": (0.7, 1.6, "float"),
    "bb_period": (15, 70, "int"),
    "max_hold": (10, 60, "int"),
}

# Constantes fijas del criterio (no son parámetros libres, no cambian la lógica
# de la señal por sí solas, solo escalan las ventanas fijas indicadas en la idea).
ZSCORE_WINDOW = 200
VOL_WINDOW = 100
BB_STD = 2.0


def indicators(df, ret_lookback, z_threshold, vol_ratio, bb_period, max_hold):
    close = df["close"]
    volume = df["volume"]

    # Retorno de las últimas `ret_lookback` barras (usa solo información pasada).
    ret_n = close.pct_change(ret_lookback)

    # Desviación estándar de ese retorno medida sobre una ventana móvil de 200 barras.
    ret_std200 = ret_n.rolling(ZSCORE_WINDOW).std()

    # Z-score del impulso reciente.
    z_score = ret_n / ret_std200

    # Actividad (volumen de tics) durante las últimas `ret_lookback` barras
    # comparada contra su media de VOL_WINDOW barras.
    vol_avg_short = volume.rolling(ret_lookback).mean()
    vol_avg_long = volume.rolling(VOL_WINDOW).mean()
    vol_participation = vol_avg_short / vol_avg_long

    # Bandas de Bollinger sobre `bb_period` barras.
    bb_mid = close.rolling(bb_period).mean()
    bb_std_val = close.rolling(bb_period).std()
    bb_lower = bb_mid - BB_STD * bb_std_val
    bb_upper = bb_mid + BB_STD * bb_std_val

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["ret_std200"] = ret_std200
    out["z_score"] = z_score
    out["vol_avg_short"] = vol_avg_short
    out["vol_avg_long"] = vol_avg_long
    out["vol_participation"] = vol_participation
    out["bb_mid"] = bb_mid
    out["bb_lower"] = bb_lower
    out["bb_upper"] = bb_upper
    return out


def generate_signals(df, ret_lookback, z_threshold, vol_ratio, bb_period, max_hold):
    ind = indicators(df, ret_lookback, z_threshold, vol_ratio, bb_period, max_hold)
    close = df["close"]

    # (a) caída de impulso extendida más allá del umbral de desviaciones estándar
    cond_a = ind["ret_n"] < (-z_threshold * ind["ret_std200"])

    # (b) sin participación amplia de actividad durante la caída
    cond_b = ind["vol_avg_short"] <= (vol_ratio * ind["vol_avg_long"])

    # (c) precio por debajo de la banda inferior de Bollinger
    cond_c = close < ind["bb_lower"]

    entry_raw = (cond_a & cond_b & cond_c).fillna(False)

    # Cruce de close por encima de la media móvil (misma ventana que Bollinger)
    cross_above = (close > ind["bb_mid"]) & (close.shift(1) <= ind["bb_mid"].shift(1))
    cross_above = cross_above.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_raw_vals = entry_raw.to_numpy()
    cross_vals = cross_above.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if cross_vals[i] or bars_in_pos >= max_hold:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_raw_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits