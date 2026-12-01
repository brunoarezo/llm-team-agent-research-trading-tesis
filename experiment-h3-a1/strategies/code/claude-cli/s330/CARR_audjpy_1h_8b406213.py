import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (5, 30, "int"),
    "n_atr": (5, 30, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "n_ref": (10, 80, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_corta, n_atr, k_entrada, n_ref, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_corta = close.rolling(n_corta).mean()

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

    retroceso_umbral = sma_corta - k_entrada * atr
    close_ref = close.shift(n_ref)
    estructura_carry = close - close_ref

    out = pd.DataFrame(index=df.index)
    out["sma_corta"] = sma_corta
    out["atr"] = atr
    out["retroceso_umbral"] = retroceso_umbral
    out["close_ref"] = close_ref
    out["estructura_carry"] = estructura_carry
    return out


def generate_signals(df, n_corta, n_atr, k_entrada, n_ref, hold_max):
    close = df["close"]
    ind = indicators(df, n_corta, n_atr, k_entrada, n_ref, hold_max)

    retroceso_ok = close < ind["retroceso_umbral"]
    estructura_ok = ind["estructura_carry"] > 0

    raw_entry = (retroceso_ok & estructura_ok).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            sma_i = ind["sma_corta"].iloc[i]
            close_i = close.iloc[i]
            absorbed = pd.notna(sma_i) and close_i >= sma_i
            timed_out = bars_in_trade >= hold_max
            if absorbed or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if i > 0 and raw_entry.iloc[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits