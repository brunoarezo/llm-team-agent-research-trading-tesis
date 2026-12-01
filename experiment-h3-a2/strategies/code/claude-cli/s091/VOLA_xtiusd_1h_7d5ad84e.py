import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "lookback": (30, 150, "int"),
    "q_low": (0.10, 0.40, "float"),
    "range_n": (10, 50, "int"),
    "hold_max": (10, 80, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, lookback, q_low, range_n, hold_max):
    atr = _atr(df, atr_n)

    # Umbral de contracción: percentil rodante q_low de ATR, usando solo
    # información hasta la barra actual (min_periods evita ventanas incompletas
    # sesgadas al arranque).
    atr_qlow = atr.rolling(lookback, min_periods=lookback).quantile(q_low)
    atr_median = atr.rolling(lookback, min_periods=lookback).median()

    is_contraction = atr < atr_qlow

    range_high = df["high"].rolling(range_n, min_periods=range_n).max()
    range_low = df["low"].rolling(range_n, min_periods=range_n).min()
    range_mean = df["close"].rolling(range_n, min_periods=range_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_qlow"] = atr_qlow
    out["atr_median"] = atr_median
    out["is_contraction"] = is_contraction
    out["range_high_prev"] = range_high.shift(1)
    out["range_low_prev"] = range_low.shift(1)
    out["range_mean"] = range_mean
    return out


def generate_signals(df, atr_n, lookback, q_low, range_n, hold_max):
    ind = indicators(df, atr_n, lookback, q_low, range_n, hold_max)

    # Régimen de contracción confirmado en la barra anterior (ya cerrada).
    contraction_prev = ind["is_contraction"].shift(1).fillna(False).astype(bool)

    # Ruptura alcista: el close de la barra cerrada supera el máximo de las
    # range_n barras previas (ya excluye la barra actual por el shift(1)).
    breakout_up = df["close"] > ind["range_high_prev"]

    entries = (contraction_prev & breakout_up).fillna(False)

    # Condición de salida por expansión de volatilidad + reversión del precio
    # por debajo de la media del rango.
    vol_expanded = ind["atr"] > ind["atr_median"]
    close_below_mean = df["close"] < ind["range_mean"]
    exit_vol_mean = (vol_expanded & close_below_mean).fillna(False)

    # Stop: precio cae por debajo del mínimo previo a la ruptura de entrada.
    # Se propaga el nivel de referencia (range_low_prev) mientras la posición
    # esté abierta, usando solo el valor vigente en el momento de cada entrada.
    entry_stop_level = ind["range_low_prev"].where(entries).ffill()
    stop_hit = (df["close"] < entry_stop_level).fillna(False)

    n = len(df)
    exits = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    exit_vol_mean_arr = exit_vol_mean.to_numpy()
    stop_hit_arr = stop_hit.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_vol_mean_arr[i] or stop_hit_arr[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        elif entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits