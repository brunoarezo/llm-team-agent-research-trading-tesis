import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (10, 100, "int"),
    "vol_pctile": (30.0, 80.0, "float"),
    "trend_lookback": (30, 250, "int"),
    "exit_pctile": (60.0, 95.0, "float"),
    "min_hold": (2, 15, "int"),
}


def indicators(df, vol_lookback, vol_pctile, trend_lookback, exit_pctile, min_hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada: desviación típica de los retornos log de las
    # últimas vol_lookback barras (solo pasado).
    rv = log_ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # Percentiles rolantes de rv sobre las últimas 1000 barras (sin mirar
    # al futuro: cada valor usa solo barras hasta la actual).
    rv_win = 1000
    rv_min_periods = max(vol_lookback * 2, 50)

    rv_entry_thresh = rv.rolling(window=rv_win, min_periods=rv_min_periods).quantile(
        vol_pctile / 100.0
    )
    rv_exit_thresh = rv.rolling(window=rv_win, min_periods=rv_min_periods).quantile(
        exit_pctile / 100.0
    )

    # Media móvil de tendencia (filtro de régimen).
    sma = close.rolling(window=trend_lookback, min_periods=trend_lookback).mean()

    out = pd.DataFrame(
        {
            "rv": rv,
            "rv_entry_thresh": rv_entry_thresh,
            "rv_exit_thresh": rv_exit_thresh,
            "sma": sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_lookback, vol_pctile, trend_lookback, exit_pctile, min_hold):
    ind = indicators(
        df,
        vol_lookback=vol_lookback,
        vol_pctile=vol_pctile,
        trend_lookback=trend_lookback,
        exit_pctile=exit_pctile,
        min_hold=min_hold,
    )

    close = df["close"]
    rv = ind["rv"]
    rv_entry_thresh = ind["rv_entry_thresh"]
    rv_exit_thresh = ind["rv_exit_thresh"]
    sma = ind["sma"]

    valid_entry = rv.notna() & rv_entry_thresh.notna() & sma.notna()
    valid_exit = rv.notna() & rv_exit_thresh.notna() & sma.notna()

    raw_entry = (rv < rv_entry_thresh) & (close > sma) & valid_entry
    raw_exit = ((rv > rv_exit_thresh) | (close < sma)) & valid_exit

    raw_entry = raw_entry.to_numpy()
    raw_exit = raw_exit.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= min_hold and raw_exit[i]:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits