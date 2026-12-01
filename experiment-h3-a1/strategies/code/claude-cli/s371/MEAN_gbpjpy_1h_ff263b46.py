import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rng_mult": (1.2, 3.5, "float"),
    "low_n": (5, 40, "int"),
    "rec_frac": (0.4, 0.9, "float"),
    "drop_n": (3, 20, "int"),
}


def indicators(df, atr_n, rng_mult, low_n, rec_frac, drop_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado hasta dos barras atras: shift(2) sobre el rolling mean de tr
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(2)

    rng_prev = (high - low).shift(1)
    low_prev = low.shift(1)
    close_prev = close.shift(1)
    high_prev = high.shift(1)

    # minimo de las ultimas low_n barras anteriores a la barra señal (incluyendo la señal), evaluado en t-1
    rolling_min_low_prev = low.rolling(low_n, min_periods=low_n).min().shift(1)

    rng_ratio = rng_prev / atr

    recovery_level = low_prev + rec_frac * rng_prev

    cum_ret_drop = close.pct_change(drop_n).shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rng_prev"] = rng_prev
    out["rng_ratio"] = rng_ratio
    out["low_prev"] = low_prev
    out["high_prev"] = high_prev
    out["close_prev"] = close_prev
    out["rolling_min_low_prev"] = rolling_min_low_prev
    out["recovery_level"] = recovery_level
    out["cum_ret_drop"] = cum_ret_drop

    return out


def generate_signals(df, atr_n, rng_mult, low_n, rec_frac, drop_n):
    ind = indicators(df, atr_n, rng_mult, low_n, rec_frac, drop_n)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    cond_amplitude = ind["rng_prev"] > rng_mult * ind["atr"]
    cond_stoprun = ind["low_prev"] <= ind["rolling_min_low_prev"]
    cond_absorbed = ind["close_prev"] > ind["recovery_level"]
    cond_drop = ind["cum_ret_drop"] < 0

    signal = cond_amplitude & cond_stoprun & cond_absorbed & cond_drop
    signal = signal.fillna(False)

    entries = signal

    # Niveles de referencia de la barra de señal (la barra anterior en el momento de evaluar la entrada)
    signal_high = ind["high_prev"]
    signal_low = ind["low_prev"]

    exit_up = close > signal_high
    exit_down = close < signal_low

    exits_raw = (exit_up | exit_down).fillna(False)

    exits = exits_raw & (~entries)

    return entries, exits