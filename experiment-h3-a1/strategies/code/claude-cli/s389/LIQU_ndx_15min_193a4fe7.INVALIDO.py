import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "k": (0.3, 3.0, "float"),
    "vol_mult": (1.0, 4.0, "float"),
    "ma_len": (10, 40, "int"),
    "hold_bars": (2, 12, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, atr_len, k, vol_mult, ma_len, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr = _atr(df, atr_len)
    # ATR conocido ANTES de la barra t: el de la barra previa.
    atr_prev = atr.shift(1)

    bar_return = close / open_ - 1.0
    drop_threshold = -k * (atr_prev / close.shift(1))

    vol_ma = volume.rolling(window=50, min_periods=50).mean().shift(1)
    vol_ratio = volume / vol_ma

    rng = (high - low).replace(0.0, np.nan)
    reabsorption = (close - low) / rng

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["bar_return"] = bar_return
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["reabsorption"] = reabsorption
    out["ma"] = ma
    out["close_vs_ma"] = close - ma
    return out


def generate_signals(df, atr_len, k, vol_mult, ma_len, hold_bars):
    ind = indicators(df, atr_len, k, vol_mult, ma_len, hold_bars)
    close = df["close"]

    cond_drop = ind["bar_return"] < ind["drop_threshold"]
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_reabs = ind["reabsorption"] > 0.33
    cond_below_ma = ind["close_vs_ma"] < 0.0

    raw_signal = (cond_drop & cond_vol & cond_reabs & cond_below_ma).fillna(False)
    ma = ind["ma"]
    close_ge_ma = (close >= ma).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_vals = raw_signal.to_numpy()
    close_ge_ma_vals = close_ge_ma.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if close_ge_ma_vals[i] or bars_in_position >= hold_bars:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits