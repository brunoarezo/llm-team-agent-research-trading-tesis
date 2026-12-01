import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 150, "int"),
    "range_mult": (1.5, 5.0, "float"),
    "contract_mult": (0.4, 1.3, "float"),
    "max_hold": (2, 24, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return tr, atr


def indicators(df, atr_len, range_mult, contract_mult, max_hold):
    tr, atr = _atr(df, atr_len)
    bar_range = df["high"] - df["low"]
    atr_prev = atr.shift(1)

    perforation = df["low"] < df["low"].shift(1)
    rejection = df["close"] > df["low"].shift(1)
    bullish_close = df["close"] > df["open"]
    spike = bar_range >= (range_mult * atr_prev)

    avg_range_3 = bar_range.rolling(3, min_periods=3).mean()
    contraction_level = contract_mult * atr

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["atr_prev"] = atr_prev
    out["spike"] = spike.astype(float)
    out["perforation"] = perforation.astype(float)
    out["rejection"] = rejection.astype(float)
    out["bullish_close"] = bullish_close.astype(float)
    out["avg_range_3"] = avg_range_3
    out["contraction_level"] = contraction_level
    return out


def generate_signals(df, atr_len, range_mult, contract_mult, max_hold):
    ind = indicators(df, atr_len, range_mult, contract_mult, max_hold)

    setup = (
        (ind["spike"] > 0)
        & (ind["perforation"] > 0)
        & (ind["rejection"] > 0)
        & (ind["bullish_close"] > 0)
    )

    # Entrada en la apertura de t+1: la señal de la barra t dispara entrada en t+1.
    entries = setup.shift(1).fillna(False).astype(bool)

    contraction = ind["avg_range_3"] < ind["contraction_level"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
            continue

        bars_held = i - entry_idx
        cond_contraction = bool(contraction.iloc[i]) if pd.notna(contraction.iloc[i]) else False
        cond_time = bars_held >= max_hold

        if cond_contraction or cond_time:
            exits.iloc[i] = True
            in_position = False
            entry_idx = -1

    # Evitar entrar y salir en la misma barra si el gatillo de salida coincide con la entrada.
    exits = exits & (~entries)

    return entries, exits