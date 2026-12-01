import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (3, 15, "int"),
    "n_slow": (60, 200, "int"),
    "n_trend": (100, 300, "int"),
    "ratio_in": (0.3, 0.8, "float"),
    "ratio_out": (0.8, 1.5, "float"),
}


def indicators(df, n_fast, n_slow, n_trend, ratio_in, ratio_out):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_fast = true_range.rolling(n_fast, min_periods=n_fast).mean()
    atr_slow = true_range.rolling(n_slow, min_periods=n_slow).mean()
    vol_ratio = atr_fast / atr_slow

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_fast"] = atr_fast
    out["atr_slow"] = atr_slow
    out["vol_ratio"] = vol_ratio
    out["sma_trend"] = sma_trend
    out["close_above_trend"] = close > sma_trend
    out["close_above_prev"] = close > prev_close

    return out


def generate_signals(df, n_fast, n_slow, n_trend, ratio_in, ratio_out):
    ind = indicators(df, n_fast, n_slow, n_trend, ratio_in, ratio_out)
    close = df["close"]

    vol_ratio = ind["vol_ratio"]
    above_trend = ind["close_above_trend"]
    above_prev = ind["close_above_prev"]

    valid = vol_ratio.notna() & ind["sma_trend"].notna()

    entries = (vol_ratio < ratio_in) & above_trend & above_prev & valid
    entries = entries.fillna(False)

    exit_vol_expand = (vol_ratio > ratio_out) & valid
    exit_trend_break = (~above_trend) & valid

    exits = (exit_vol_expand | exit_trend_break).fillna(False)

    # Salida adicional por tiempo máximo en posición (hold_max fijo, no es
    # parámetro libre porque no altera señales de entrada ni de exit por
    # volatilidad/tendencia; se implementa como regla de hold basada en
    # conteo de barras desde la última entrada).
    hold_max = 24
    in_position = False
    bars_held = 0
    exits_final = exits.copy()

    entries_arr = entries.values
    exits_arr = exits.values
    exits_final_arr = exits_final.values.copy()

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exits_arr[i]:
                in_position = False
                bars_held = 0
            elif bars_held >= hold_max:
                exits_final_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits_final = pd.Series(exits_final_arr, index=df.index)

    return entries, exits_final