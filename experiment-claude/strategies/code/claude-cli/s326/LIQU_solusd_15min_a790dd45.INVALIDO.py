import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.5, 4.0, "float"),
    "m": (1.2, 4.0, "float"),
    "ma_long": (50, 300, "int"),
    "hold_max": (4, 96, "int"),
}


def indicators(df, n, k, m, ma_long, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    # std y volumen medio calculados con barras PREVIAS (shift(1)) para no
    # inflar el propio umbral con la barra de capitulación que se evalúa.
    ret_std = ret.rolling(n, min_periods=n).std().shift(1)
    vol_ma = volume.rolling(n, min_periods=n).mean().shift(1)
    ma_short = close.rolling(n, min_periods=n).mean()
    ma_long_s = close.rolling(ma_long, min_periods=ma_long).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_ma"] = vol_ma
    out["ma_short"] = ma_short
    out["ma_long"] = ma_long_s
    out["drop_threshold"] = -k * ret_std
    out["vol_threshold"] = m * vol_ma
    return out


def generate_signals(df, n, k, m, ma_long, hold_max):
    ind = indicators(df, n, k, m, ma_long, hold_max)
    close = df["close"]
    volume = df["volume"]

    cond_drop = ind["ret"] < ind["drop_threshold"]
    cond_vol = volume > ind["vol_threshold"]
    cond_regime = close > ind["ma_long"]

    raw_entry = (cond_drop & cond_vol & cond_regime).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    ma_short = ind["ma_short"]

    for i in range(len(df)):
        if not in_position:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            ms = ma_short.iloc[i]
            recovered = bool(close.iloc[i] > ms) if not np.isnan(ms) else False
            timed_out = bars_in_pos >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False

    return entries, exits