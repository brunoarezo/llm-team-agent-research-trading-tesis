import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.2, 4.0, "float"),
    "vol_n": (10, 60, "int"),
    "ret_max": (0.2, 1.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def indicators(df, vol_mult, vol_n, ret_max, atr_n, hold_max):
    vol_median = df["volume"].rolling(vol_n, min_periods=vol_n).median()
    vol_ratio = df["volume"] / vol_median

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    prev_close = df["close"].shift(1)
    price_change = df["close"] - prev_close
    abs_price_change = price_change.abs()
    displacement_threshold = ret_max * atr

    bearish = (df["close"] < prev_close).astype(float)

    out = pd.DataFrame(
        {
            "vol_ratio": vol_ratio,
            "atr": atr,
            "price_change": price_change,
            "abs_price_change": abs_price_change,
            "displacement_threshold": displacement_threshold,
            "bearish": bearish,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_mult, vol_n, ret_max, atr_n, hold_max):
    vol_median = df["volume"].rolling(vol_n, min_periods=vol_n).median()
    vol_ratio = df["volume"] / vol_median
    high_activity = vol_ratio > vol_mult

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    prev_close = df["close"].shift(1)
    price_change = df["close"] - prev_close
    abs_price_change = price_change.abs()
    low_displacement = abs_price_change < (ret_max * atr)

    bearish = df["close"] < prev_close

    raw_signal = (high_activity & low_displacement & bearish).fillna(False)

    # La señal se evalúa sobre la barra cerrada t; la entrada ocurre en la
    # apertura de la barra siguiente t+1.
    entries_candidate = raw_signal.shift(1).fillna(False).to_numpy()

    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    signal_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            if close[i] > signal_high or bars_held >= hold_max:
                exits[i] = True
                in_pos = False

        if (not in_pos) and entries_candidate[i]:
            entries[i] = True
            in_pos = True
            bars_held = 0
            # La barra de señal es la anterior (i-1), origen del disparo.
            signal_high = high[i - 1] if i - 1 >= 0 else np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits