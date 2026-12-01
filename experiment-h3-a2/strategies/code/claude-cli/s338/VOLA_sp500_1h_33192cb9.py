import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (5, 30, "int"),
    "mult_expansion": (1.2, 3.0, "float"),
    "pos_cierre": (0.5, 0.9, "float"),
    "ventana_sma": (10, 48, "int"),
    "hold_bars": (2, 15, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, ventana_atr, mult_expansion, pos_cierre, ventana_sma, hold_bars):
    tr = _true_range(df)
    # ATR calculado hasta la barra ANTERIOR, sin contaminar con la barra actual
    atr_prev = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean().shift(1)

    rango_barra = df["high"] - df["low"]
    pos_en_rango = (df["close"] - df["low"]) / rango_barra.replace(0, np.nan)

    sma_close = df["close"].rolling(window=ventana_sma, min_periods=ventana_sma).mean()

    expansion_ratio = tr / atr_prev

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_prev"] = atr_prev
    out["expansion_ratio"] = expansion_ratio
    out["pos_en_rango"] = pos_en_rango
    out["sma_close"] = sma_close
    out["barra_bajista"] = (df["close"] < df["open"]).astype(float)
    return out


def generate_signals(df, ventana_atr, mult_expansion, pos_cierre, ventana_sma, hold_bars):
    ind = indicators(df, ventana_atr, mult_expansion, pos_cierre, ventana_sma, hold_bars)

    cond_expansion = ind["expansion_ratio"] > mult_expansion
    cond_bajista = df["close"] < df["open"]
    cond_absorcion = ind["pos_en_rango"] > pos_cierre
    cond_no_alcista = df["close"] < ind["sma_close"]

    entry_signal = cond_expansion & cond_bajista & cond_absorcion & cond_no_alcista
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_bar_high = np.nan

    entry_idx = np.flatnonzero(entry_signal.values)
    entry_set = set(entry_idx.tolist())

    highs = df["high"].values

    i = 0
    while i < n:
        if not in_position:
            if i in entry_set:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_bar_high = highs[i]
        else:
            bars_in_trade += 1
            hit_target = highs[i] > entry_bar_high
            time_up = bars_in_trade >= hold_bars
            if hit_target or time_up:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_bar_high = np.nan
        i += 1

    return entries, exits