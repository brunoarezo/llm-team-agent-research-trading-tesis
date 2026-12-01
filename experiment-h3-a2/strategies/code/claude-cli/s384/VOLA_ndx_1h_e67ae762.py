import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mult_rango": (1.2, 3.5, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "ma_largo": (50, 250, "int"),
    "hold_bars": (3, 30, "int"),
    "atr_periodo": (7, 21, "int"),
}


def indicators(df, mult_rango, mult_vol, ma_largo, hold_bars, atr_periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_periodo).mean().shift(1)

    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0, np.nan)
    bar_return = close - df["open"]

    sma_close = close.rolling(ma_largo).mean()
    vol_sma = volume.rolling(50).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr
    out["bar_range"] = bar_range
    out["close_pos_in_range"] = close_pos
    out["bar_return"] = bar_return
    out["sma_close"] = sma_close
    out["vol_sma_prev"] = vol_sma
    out["range_ratio"] = bar_range / atr
    out["vol_ratio"] = volume / vol_sma
    return out


def generate_signals(df, mult_rango, mult_vol, ma_largo, hold_bars, atr_periodo):
    ind = indicators(df, mult_rango, mult_vol, ma_largo, hold_bars, atr_periodo)
    close = df["close"]
    high = df["high"]

    capitulacion = (
        (ind["bar_range"] > mult_rango * ind["atr_prev"])
        & (ind["close_pos_in_range"] < 0.25)
        & (ind["bar_return"] < 0)
    )
    estructura_alcista = close > ind["sma_close"]
    saturacion_volumen = df["volume"] > mult_vol * ind["vol_sma_prev"]

    entries = capitulacion & estructura_alcista & saturacion_volumen
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values
    high_vals = high.values
    sma_vals = ind["sma_close"].values

    for i in entry_idx:
        target_high = high_vals[i]
        limit = min(i + hold_bars, n - 1)
        exit_j = None
        for j in range(i + 1, limit + 1):
            if close_vals[j] > target_high:
                exit_j = j
                break
            if not np.isnan(sma_vals[j]) and close_vals[j] < sma_vals[j]:
                exit_j = j
                break
        if exit_j is None:
            exit_j = limit
        exits.iloc[exit_j] = True

    return entries, exits