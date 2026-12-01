import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (7, 40, "int"),
    "ma_len": (10, 80, "int"),
    "n_bajadas": (2, 4, "int"),
    "umbral_z": (-3.0, -1.0, "float"),
    "hold_max": (2, 20, "int"),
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


def indicators(df, atr_len, ma_len, n_bajadas, umbral_z, hold_max):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_len).mean()

    ma = close.rolling(ma_len).mean()
    z = (close - ma) / atr

    down_day = close < close.shift(1)
    # cuenta de caidas consecutivas incluyendo la barra actual
    down_streak = down_day.astype(int).groupby(
        (~down_day).cumsum()
    ).cumsum()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["z"] = z
    out["true_range"] = tr
    out["down_streak"] = down_streak
    return out


def generate_signals(df, atr_len, ma_len, n_bajadas, umbral_z, hold_max):
    ind = indicators(df, atr_len, ma_len, n_bajadas, umbral_z, hold_max)

    z = ind["z"]
    tr = ind["true_range"]
    atr = ind["atr"]
    down_streak = ind["down_streak"]

    cond_bajadas = down_streak >= n_bajadas
    cond_z = z < umbral_z
    cond_rango = tr > 1.5 * atr

    entry_raw = (cond_bajadas & cond_z & cond_rango).fillna(False)

    valid = z.notna() & atr.notna()
    entry_raw = entry_raw & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    z_vals = z.values
    entry_vals = entry_raw.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            zi = z_vals[i]
            if (not np.isnan(zi) and zi > 0) or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits