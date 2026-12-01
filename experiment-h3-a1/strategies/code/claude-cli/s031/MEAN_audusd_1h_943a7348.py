import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 10, "int"),
    "vol_lookback": (240, 720, "int"),
    "entry_threshold": (0.2, 1.0, "float"),
    "tp_mult": (0.5, 1.5, "float"),
    "stop_mult": (1.0, 2.0, "float"),
}


def indicators(df, k, vol_lookback, entry_threshold, tp_mult, stop_mult):
    close = df["close"]

    returns = close.pct_change()
    vol = returns.rolling(window=vol_lookback, min_periods=vol_lookback).std()
    cum_ret_k = close / close.shift(k) - 1.0
    entry_score = cum_ret_k / vol

    ind = pd.DataFrame(
        {
            "returns": returns,
            "vol": vol,
            "cum_ret_k": cum_ret_k,
            "entry_score": entry_score,
        },
        index=df.index,
    )
    return ind


def generate_signals(df, k, vol_lookback, entry_threshold, tp_mult, stop_mult):
    ind = indicators(df, k, vol_lookback, entry_threshold, tp_mult, stop_mult)

    n = len(df)
    hour = df.index.hour
    open_ = df["open"].values
    close = df["close"].values
    cum_ret_k = ind["cum_ret_k"].values
    vol = ind["vol"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Señal de decisión: barra que cierra el bloque 20:00-22:00 UTC (fin NY),
    # detectada como la barra cuya hora de apertura es 21 (cierra a las 22:00).
    decision_signal = np.zeros(n, dtype=bool)
    for i in range(n):
        if hour[i] == 21 and not np.isnan(cum_ret_k[i]) and not np.isnan(vol[i]) and vol[i] > 0:
            if cum_ret_k[i] < -entry_threshold * vol[i]:
                decision_signal[i] = True

    in_position = False
    entry_price = np.nan
    vol_ref = np.nan

    for i in range(n):
        if not in_position:
            if i > 0 and hour[i] == 22 and decision_signal[i - 1]:
                entries[i] = True
                in_position = True
                entry_price = open_[i]
                vol_ref = vol[i - 1]
        else:
            ret_since_entry = close[i] / entry_price - 1.0

            if hour[i] == 6:
                # fin de la sesión asiática (barra que cierra a las 07:00 UTC)
                exits[i] = True
                in_position = False
            elif not np.isnan(vol_ref) and vol_ref > 0 and ret_since_entry >= tp_mult * vol_ref:
                exits[i] = True
                in_position = False
            elif not np.isnan(vol_ref) and vol_ref > 0 and ret_since_entry <= -stop_mult * vol_ref:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s