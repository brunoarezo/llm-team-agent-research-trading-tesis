import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),   # periodo de la media movil de largo plazo (estructura alcista)
    "n_alto": (10, 60, "int"),       # barras hacia atras para el maximo reciente (referencia del retroceso)
    "pull_atr": (0.5, 4.0, "float"), # profundidad minima del retroceso, en multiplos de ATR
    "atr_n": (5, 30, "int"),         # periodo del ATR usado para normalizar el retroceso
    "hold_max": (10, 120, "int"),    # barras maximas en la operacion antes de salir por tiempo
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
    return tr.rolling(atr_n).mean()


def indicators(df, ma_largo, n_alto, pull_atr, atr_n, hold_max):
    # hold_max no participa en el calculo de indicadores continuos: solo
    # controla el tiempo maximo en posicion dentro de generate_signals.
    sma_largo = df["close"].rolling(ma_largo).mean()
    atr = _atr(df, atr_n)

    # Maximo de las n_alto barras previas a la barra actual (excluye la barra
    # en curso mediante shift(1), evitando usar informacion futura).
    rolling_high_prev = df["high"].rolling(n_alto).max().shift(1)

    pullback_price = rolling_high_prev - df["close"]
    pullback_atr = pullback_price / atr

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["atr"] = atr
    out["rolling_high_prev"] = rolling_high_prev
    out["pullback_price"] = pullback_price
    out["pullback_atr"] = pullback_atr
    return out


def generate_signals(df, ma_largo, n_alto, pull_atr, atr_n, hold_max):
    ind = indicators(
        df,
        ma_largo=ma_largo,
        n_alto=n_alto,
        pull_atr=pull_atr,
        atr_n=atr_n,
        hold_max=hold_max,
    )

    close = df["close"]
    open_ = df["open"]

    uptrend = close > ind["sma_largo"]
    pullback_ok = ind["pullback_atr"] >= pull_atr
    trigger = (close > open_) & (close > close.shift(1))

    raw_entry = (uptrend & pullback_ok & trigger).fillna(False)
    trend_break = (close < ind["sma_largo"]).fillna(False)

    target = ind["rolling_high_prev"].to_numpy()
    close_arr = close.to_numpy()
    trend_break_arr = trend_break.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    entry_target = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i] and not np.isnan(target[i]):
                in_position = True
                bars_held = 0
                entry_target = target[i]
                entries[i] = True
        else:
            bars_held += 1
            reached_target = (not np.isnan(entry_target)) and (close_arr[i] >= entry_target)
            broke_trend = trend_break_arr[i]
            time_out = bars_held >= hold_max

            if reached_target or broke_trend or time_out:
                exits[i] = True
                in_position = False
                bars_held = 0
                entry_target = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits