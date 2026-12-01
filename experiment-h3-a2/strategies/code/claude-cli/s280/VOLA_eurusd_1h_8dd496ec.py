import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
    "close_pos_thresh": (0.15, 0.5, "float"),
}


def indicators(df, atr_n, exp_mult, hold_bars, close_pos_thresh):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # media del rango verdadero de las atr_n barras ANTERIORES a la actual
    atr_prev = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    expansion_ratio = tr / atr_prev.replace(0, np.nan)

    expansion_cond = (tr > exp_mult * atr_prev) & (close_pos < close_pos_thresh)
    entry_signal = expansion_cond.shift(1).fillna(False).astype(bool)

    trigger_high_raw = high.shift(1).where(entry_signal)
    trigger_high = trigger_high_raw.ffill()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_prev": atr_prev,
            "close_pos": close_pos,
            "expansion_ratio": expansion_ratio,
            "trigger_high": trigger_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, exp_mult, hold_bars, close_pos_thresh):
    ind = indicators(df, atr_n, exp_mult, hold_bars, close_pos_thresh)

    close = df["close"]
    tr = ind["true_range"]
    atr_prev = ind["atr_prev"]
    close_pos = ind["close_pos"]
    trigger_high = ind["trigger_high"]

    expansion_cond = (tr > exp_mult * atr_prev) & (close_pos < close_pos_thresh)
    entries = expansion_cond.shift(1).fillna(False).astype(bool)

    exit_price = (close > trigger_high).fillna(False)
    exit_time = entries.shift(hold_bars).fillna(False).astype(bool)

    exits = (exit_price | exit_time).fillna(False).astype(bool)

    return entries, exits