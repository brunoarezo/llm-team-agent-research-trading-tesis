import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 16, "int"),
    "r_min": (1.1, 2.0, "float"),
    "hold": (3, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n, r_min, hold):
    close = df["close"]
    open_ = df["open"]

    tr = _true_range(df)
    atr = tr.rolling(window=n, min_periods=n).mean()

    up_mask = (close > open_).astype(float)
    down_mask = (close < open_).astype(float)

    up_tr = tr * up_mask
    down_tr = tr * down_mask

    # Suma de rango verdadero y conteo de barras alcistas/bajistas en la ventana de n barras cerradas.
    # Se usa shift(1) para que, al cierre de la barra actual, la ventana cubra las n barras
    # previas ya cerradas (sin incluir la barra en curso).
    up_tr_sum = up_tr.shift(1).rolling(window=n, min_periods=n).sum()
    down_tr_sum = down_tr.shift(1).rolling(window=n, min_periods=n).sum()
    up_count = up_mask.shift(1).rolling(window=n, min_periods=n).sum()
    down_count = down_mask.shift(1).rolling(window=n, min_periods=n).sum()

    up_mean = up_tr_sum / up_count.replace(0, np.nan)
    down_mean = down_tr_sum / down_count.replace(0, np.nan)

    r = up_mean / down_mean.replace(0, np.nan)

    enough_sample = (up_count >= 2) & (down_count >= 2)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["up_count"] = up_count
    out["down_count"] = down_count
    out["up_mean_tr"] = up_mean
    out["down_mean_tr"] = down_mean
    out["r"] = r
    out["enough_sample"] = enough_sample
    out["r_min"] = r_min
    out["hold"] = hold

    return out


def generate_signals(df, n, r_min, hold):
    ind = indicators(df, n, r_min, hold)

    r = ind["r"]
    enough_sample = ind["enough_sample"]
    atr = ind["atr"]

    long_signal = enough_sample & (r >= r_min)
    long_signal = long_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n_bars = len(df)
    close = df["close"].values
    atr_vals = atr.values
    signal_vals = long_signal.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1

            stop_hit = (not np.isnan(entry_atr)) and (
                close[i] < entry_price - 2.0 * entry_atr
            )
            hold_hit = bars_in_trade >= hold

            if stop_hit or hold_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if signal_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr_vals[i]
            bars_in_trade = 0

    return entries, exits