import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (3, 15, "int"),
    "n_larga": (20, 80, "int"),
    "ratio_calma": (0.5, 0.95, "float"),
    "ratio_rotura": (1.05, 1.6, "float"),
    "hold_max": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_corta, n_larga, ratio_calma, ratio_rotura, hold_max):
    tr = _true_range(df)

    rv_corta = tr.rolling(window=n_corta, min_periods=n_corta).mean()
    rv_larga = tr.rolling(window=n_larga, min_periods=n_larga).mean()

    ratio_vol = rv_corta / rv_larga

    sma_larga = df["close"].rolling(window=n_larga, min_periods=n_larga).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["rv_corta"] = rv_corta
    out["rv_larga"] = rv_larga
    out["ratio_vol"] = ratio_vol
    out["sma_larga"] = sma_larga
    out["close_sobre_sma"] = df["close"] - sma_larga

    return out


def generate_signals(df, n_corta, n_larga, ratio_calma, ratio_rotura, hold_max):
    ind = indicators(df, n_corta, n_larga, ratio_calma, ratio_rotura, hold_max)

    ratio_vol = ind["ratio_vol"]
    close = df["close"]
    sma_larga = ind["sma_larga"]

    calma = ratio_vol < ratio_calma
    tendencia_alcista = close > sma_larga

    entry_cond = (calma & tendencia_alcista).fillna(False)

    rotura_vol = ratio_vol > ratio_rotura
    rotura_tendencia = close < sma_larga
    exit_cond_market = (rotura_vol | rotura_tendencia).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_vals = entry_cond.values
    exit_market_vals = exit_cond_market.values

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_market_vals[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits