import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "exp_mult": (1.1, 2.5, "float"),
    "ma_long": (100, 300, "int"),
    "hold_bars": (2, 15, "int"),
    "close_pos_thr": (0.2, 0.45, "float"),
}


def indicators(df, atr_n, exp_mult, ma_long, hold_bars, close_pos_thr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    bar_range = high - low
    rng_ratio = bar_range / atr_prev

    ma_long_series = close.rolling(ma_long, min_periods=ma_long).mean()

    denom = bar_range.replace(0, np.nan)
    close_pos = (close - low) / denom

    is_bearish_bar = close < open_
    long_structure_ok = close > ma_long_series

    out = pd.DataFrame({
        "atr_prev": atr_prev,
        "bar_range": bar_range,
        "rng_ratio": rng_ratio,
        "close_pos": close_pos,
        "ma_long": ma_long_series,
        "is_bearish_bar": is_bearish_bar.astype(float),
        "long_structure_ok": long_structure_ok.astype(float),
    }, index=df.index)

    return out


def generate_signals(df, atr_n, exp_mult, ma_long, hold_bars, close_pos_thr):
    ind = indicators(df, atr_n, exp_mult, ma_long, hold_bars, close_pos_thr)

    valid = ind["atr_prev"].notna() & ind["ma_long"].notna() & ind["close_pos"].notna()

    expansion = ind["rng_ratio"] > exp_mult
    bearish = ind["is_bearish_bar"] > 0.5
    lower_third = ind["close_pos"] < close_pos_thr
    long_ok = ind["long_structure_ok"] > 0.5

    entries = valid & expansion & bearish & lower_third & long_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"]

    signal_idx = np.flatnonzero(entries.values)
    high_vals = high.values

    for i in signal_idx:
        signal_high = high_vals[i]
        time_exit = min(i + hold_bars, n - 1)
        exit_pos = time_exit
        # buscar salida anticipada: close > high de la barra de señal
        for j in range(i + 1, time_exit + 1):
            if df["close"].values[j] > signal_high:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits