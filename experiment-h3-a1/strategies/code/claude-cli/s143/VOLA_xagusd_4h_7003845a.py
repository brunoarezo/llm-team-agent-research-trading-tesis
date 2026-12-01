import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "compresion_pct": (0.05, 0.5, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "k_atr": (1.0, 5.0, "float"),
}

_HOLD_MAX_BARRAS = 60  # tope temporal fijo de la operación (no es libre: no cambia el sesgo de la tesis)


def indicators(df, n_canal, n_atr, compresion_pct, mult_vol, k_atr):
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
    atr = tr.rolling(n_atr).mean()

    donchian_high = high.rolling(n_canal).max()
    donchian_low = low.rolling(n_canal).min()
    canal_width = donchian_high - donchian_low
    ratio = canal_width / atr

    ratio_threshold = ratio.rolling(250).quantile(compresion_pct)
    compresion = ratio < ratio_threshold

    prev_high_n = high.shift(1).rolling(n_canal).max()

    vol_mean = volume.rolling(n_atr).mean()
    vol_mean_prev = vol_mean.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["canal_width"] = canal_width
    out["ratio"] = ratio
    out["ratio_threshold"] = ratio_threshold
    out["compresion"] = compresion.astype(float)
    out["prev_high_n"] = prev_high_n
    out["vol_mean_prev"] = vol_mean_prev
    out["vol_confirm_ratio"] = volume / (mult_vol * vol_mean_prev)
    return out


def generate_signals(df, n_canal, n_atr, compresion_pct, mult_vol, k_atr):
    ind = indicators(df, n_canal, n_atr, compresion_pct, mult_vol, k_atr)

    atr = ind["atr"]
    compresion_prev = ind["compresion"].shift(1).fillna(0).astype(bool)
    breakout_raw = (df["close"] > ind["prev_high_n"]).fillna(False)
    vol_confirm = (df["volume"] > mult_vol * ind["vol_mean_prev"]).fillna(False)

    entry_signal = (breakout_raw & compresion_prev & vol_confirm).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"]
    close = df["close"]
    atr_vals = atr.values
    n = len(df)

    in_pos = False
    entry_bar = -1
    max_high_since_entry = -np.inf

    for i in range(n):
        if not in_pos:
            if bool(entry_signal.iloc[i]) and not math.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_pos = True
                entry_bar = i
                max_high_since_entry = high.iloc[i]
        else:
            if high.iloc[i] > max_high_since_entry:
                max_high_since_entry = high.iloc[i]

            a = atr_vals[i]
            stop_level = max_high_since_entry - k_atr * a if not math.isnan(a) else -np.inf
            bars_held = i - entry_bar

            if close.iloc[i] < stop_level or bars_held >= _HOLD_MAX_BARRAS:
                exits.iloc[i] = True
                in_pos = False
                entry_bar = -1
                max_high_since_entry = -np.inf

    return entries, exits