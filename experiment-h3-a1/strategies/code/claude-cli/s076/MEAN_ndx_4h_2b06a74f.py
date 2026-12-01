import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (3, 20, "int"),
    "atr_len": (7, 30, "int"),
    "k_atr": (0.8, 3.0, "float"),
    "exit_frac": (0.2, 1.0, "float"),
    "hold_max": (3, 30, "int"),
}

# Filtro estructural de tendencia de largo plazo: no se optimiza porque su rol
# es solo confirmar que el mercado sigue en régimen alcista, no calibrar la
# señal de reversión (que depende de n_bars, atr_len, k_atr, exit_frac, hold_max).
_TREND_LEN = 50


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, n_bars, atr_len, k_atr, exit_frac, hold_max):
    atr = _atr(df, atr_len)
    ret_n = df["close"] - df["close"].shift(n_bars)
    sma_trend = df["close"].rolling(_TREND_LEN, min_periods=_TREND_LEN).mean()
    drop_threshold = -k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_n"] = ret_n
    out["ret_in_atr"] = ret_n / atr
    out["sma_trend"] = sma_trend
    out["drop_threshold"] = drop_threshold
    out["exit_target_offset"] = exit_frac * k_atr * atr
    return out


def generate_signals(df, n_bars, atr_len, k_atr, exit_frac, hold_max):
    ind = indicators(df, n_bars, atr_len, k_atr, exit_frac, hold_max)
    close = df["close"]

    valid = ind["atr"].notna() & ind["ret_n"].notna() & ind["sma_trend"].notna()
    raw_entry = valid & (ind["ret_n"] <= ind["drop_threshold"]) & (close > ind["sma_trend"])

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    offset_vals = ind["exit_target_offset"].values

    n = len(df)
    in_position = False
    entry_target = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] >= entry_target or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_target = np.nan
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                offset = offset_vals[i]
                if not np.isnan(offset):
                    entries.iloc[i] = True
                    entry_target = close_vals[i] + offset
                    in_position = True
                    bars_held = 0

    return entries, exits