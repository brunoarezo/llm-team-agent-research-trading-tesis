import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (1.2, 3.0, "float"),
    "mediana_n": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
    "stop_atr_mult": (0.2, 1.2, "float"),
}


def indicators(df, atr_n, k_atr, mediana_n, hold_max, stop_atr_mult):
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

    atr = tr.rolling(atr_n).mean()

    bar_range = high - low

    # mediana del ATR de las atr_n barras previas a la barra actual (sin incluirla)
    atr_prev = atr.shift(1)
    atr_median_prev = atr_prev.rolling(mediana_n).median()

    contraction = atr_prev < atr_median_prev
    expansion = bar_range > (k_atr * atr)

    close_pos = (close - low) / bar_range.replace(0, np.nan)
    lower_third = close_pos < 0.33

    signal_bar = expansion & lower_third & contraction

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["atr_prev"] = atr_prev
    out["atr_median_prev"] = atr_median_prev
    out["close_pos"] = close_pos
    out["expansion"] = expansion.astype(float)
    out["contraction"] = contraction.astype(float)
    out["signal_bar"] = signal_bar.astype(float)
    return out


def generate_signals(df, atr_n, k_atr, mediana_n, hold_max, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_n, k_atr, mediana_n, hold_max, stop_atr_mult)
    signal_bar = ind["signal_bar"].astype(bool)
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # La entrada se ejecuta en la apertura de la barra siguiente a la señal:
    # marcamos la entrada en la barra posterior a la barra de señal.
    entry_flag = signal_bar.shift(1).fillna(False)

    in_position = False
    entry_idx = -1
    signal_high = np.nan
    signal_low = np.nan
    signal_stop = np.nan

    for i in range(n):
        if not in_position:
            if entry_flag.iloc[i]:
                # La barra de señal es la anterior (i-1)
                sig_i = i - 1
                if sig_i >= 0:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    signal_high = high.iloc[sig_i]
                    signal_low = low.iloc[sig_i]
                    sig_atr = atr.iloc[sig_i]
                    if pd.isna(sig_atr):
                        sig_atr = 0.0
                    signal_stop = signal_low - stop_atr_mult * sig_atr
        else:
            bars_held = i - entry_idx
            c = close.iloc[i]
            hit_target = c > signal_high
            hit_stop = c < signal_stop
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                signal_high = np.nan
                signal_low = np.nan
                signal_stop = np.nan

    return entries, exits