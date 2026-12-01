import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (8, 30, "int"),
    "k": (1.1, 2.5, "float"),
    "frac": (0.45, 0.75, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, atr_n, k, frac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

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
    # ATR medido hasta t-2: se usa el valor del ATR de dos barras atrás
    atr_ref = atr.shift(2)

    rango = high - low
    rango_prev = rango.shift(1)

    rango_expandido_t = rango > k * atr_ref
    rango_expandido_prev = rango_prev > k * atr_ref

    caida_prev = open_.shift(1) > close.shift(1)
    caida_neta = close < close.shift(2)

    denom = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / denom

    out = pd.DataFrame(index=df.index)
    out["atr_ref"] = atr_ref
    out["rango_t"] = rango
    out["rango_prev"] = rango_prev
    out["rango_expandido_t"] = rango_expandido_t.astype(float)
    out["rango_expandido_prev"] = rango_expandido_prev.astype(float)
    out["caida_prev"] = caida_prev.astype(float)
    out["caida_neta"] = caida_neta.astype(float)
    out["pos_en_rango"] = pos_en_rango
    out["setup_ok"] = (
        rango_expandido_t
        & rango_expandido_prev
        & caida_prev
        & caida_neta
        & (pos_en_rango > frac)
    ).astype(float)
    out["target_high"] = high

    return out


def generate_signals(df, atr_n, k, frac, hold_bars):
    ind = indicators(df, atr_n, k, frac, hold_bars)

    setup_ok = ind["setup_ok"].fillna(0).astype(bool)

    entries = setup_ok.copy()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high_target = ind["target_high"].values
    entries_arr = entries.values

    in_position = False
    entry_idx = -1
    entry_target = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close[i] > entry_target
            timed_out = bars_held >= hold_bars
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_target = high_target[i]

    entries = entries & (~exits | (exits.index != exits.index))
    entries = entries.reindex(df.index).fillna(False)
    exits = exits.reindex(df.index).fillna(False)

    return entries, exits