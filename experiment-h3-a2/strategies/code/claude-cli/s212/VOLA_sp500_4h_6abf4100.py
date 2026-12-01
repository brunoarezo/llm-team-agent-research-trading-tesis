import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "ma_long": (50, 250, "int"),
    "hold_max": (3, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, vol_mult, ma_long, hold_max):
    tr = _true_range(df)
    # ATR de barras PREVIAS ya cerradas: se excluye la barra actual
    atr_avg = tr.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()
    sma_long = df["close"].rolling(window=ma_long, min_periods=ma_long).mean()

    bearish_expansion = (tr > vol_mult * atr_avg) & (df["close"] < df["open"])
    trend_up = df["close"] > sma_long

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_avg_prev"] = atr_avg
    out["sma_long"] = sma_long
    out["bearish_expansion"] = bearish_expansion.astype(float)
    out["trend_up"] = trend_up.astype(float)
    return out


def generate_signals(df, atr_n, vol_mult, ma_long, hold_max):
    ind = indicators(df, atr_n, vol_mult, ma_long, hold_max)
    tr = ind["true_range"]
    atr_avg = ind["atr_avg_prev"]
    sma_long = ind["sma_long"]

    entry_condition = (
        (tr > vol_mult * atr_avg)
        & (df["close"] < df["open"])
        & (df["close"] > sma_long)
        & atr_avg.notna()
        & sma_long.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    close_vals = df["close"].values
    high_vals = df["high"].values
    tr_vals = tr.values
    atr_avg_vals = atr_avg.values
    entry_cond_vals = entry_condition.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
        else:
            bars_held = i - entry_idx
            take_profit = close_vals[i] > entry_high
            vol_normalized = (not np.isnan(atr_avg_vals[i])) and (tr_vals[i] < atr_avg_vals[i])
            time_stop = bars_held >= hold_max

            if take_profit or vol_normalized or time_stop:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan

    return entries, exits