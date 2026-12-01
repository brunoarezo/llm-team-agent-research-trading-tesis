import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 30, "int"),
    "mult": (1.1, 2.5, "float"),
    "n_min": (10, 40, "int"),
    "hold_max": (3, 15, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, mult, n_min, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    tr_ratio = tr / atr_prev
    tr_ratio_prev = tr_ratio.shift(1)

    rolling_min_low = df["low"].rolling(n_min, min_periods=n_min).min()
    is_new_low = df["low"] <= rolling_min_low

    sma_atr_n = df["close"].rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["tr_ratio_curr"] = tr_ratio
    out["tr_ratio_prev"] = tr_ratio_prev
    out["rolling_min_low"] = rolling_min_low
    out["is_new_low"] = is_new_low.astype(float)
    out["sma_close"] = sma_atr_n
    out["bar_down"] = (df["close"] < df["open"]).astype(float)
    return out


def generate_signals(df, atr_n, mult, n_min, hold_max):
    ind = indicators(df, atr_n, mult, n_min, hold_max)

    expanded_curr = ind["tr_ratio_curr"] > mult
    expanded_prev = ind["tr_ratio_prev"] > mult
    close_down = df["close"] < df["open"]
    no_new_low = ind["is_new_low"] < 0.5

    raw_entry = expanded_curr & expanded_prev & close_down & no_new_low
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_idx_list = df.index

    for i in range(len(df)):
        idx = entry_idx_list[i]

        if in_position:
            bars_held += 1
            close_above_sma = (
                not pd.isna(ind["sma_close"].iloc[i])
                and df["close"].iloc[i] > ind["sma_close"].iloc[i]
            )
            if close_above_sma or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if i > 0 and raw_entry.iloc[i - 1] and not raw_entry.iloc[i - 1:i].empty:
                pass

        if not in_position and i >= 1:
            if raw_entry.iloc[i]:
                pass

    # La lógica de entrada se evalúa sobre la barra ya cerrada i,
    # y la orden se ejecuta en la apertura de la barra i+1.
    signal = raw_entry.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(len(df)):
        if not in_position:
            if signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            sma_val = ind["sma_close"].iloc[i]
            close_above_sma = (not pd.isna(sma_val)) and (df["close"].iloc[i] > sma_val)
            if close_above_sma or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits