import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (3, 15, "int"),
    "m_largo": (40, 150, "int"),
    "umbral_c": (0.35, 0.75, "float"),
    "min_barras": (2, 6, "int"),
    "hold_max": (20, 120, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_corto, m_largo, umbral_c, min_barras, hold_max):
    tr = _true_range(df)

    atr_corto = tr.rolling(n_corto, min_periods=n_corto).mean()
    atr_largo = tr.rolling(m_largo, min_periods=m_largo).mean()

    ratio = atr_corto / atr_largo
    sma_largo = df["close"].rolling(m_largo, min_periods=m_largo).mean()

    contraccion = ratio < umbral_c
    barras_contraccion = contraccion.rolling(min_barras, min_periods=min_barras).sum()
    contraccion_sostenida = barras_contraccion >= min_barras

    carry_favor = df["close"] > sma_largo

    out = pd.DataFrame(index=df.index)
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio"] = ratio
    out["sma_largo"] = sma_largo
    out["contraccion_sostenida"] = contraccion_sostenida.astype(float)
    out["carry_favor"] = carry_favor.astype(float)

    return out


def generate_signals(df, n_corto, m_largo, umbral_c, min_barras, hold_max):
    ind = indicators(df, n_corto, m_largo, umbral_c, min_barras, hold_max)

    ratio = ind["ratio"]
    sma_largo = ind["sma_largo"]
    contraccion_sostenida = ind["contraccion_sostenida"] > 0.5
    carry_favor = ind["carry_favor"] > 0.5

    valid = ratio.notna() & sma_largo.notna()

    entry_signal = contraccion_sostenida & carry_favor & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    close = df["close"].values
    ratio_v = ratio.values
    sma_v = sma_largo.values
    entry_v = entry_signal.values
    valid_v = valid.values

    for i in range(n):
        if not in_position:
            if entry_v[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_now = False

            if valid_v[i] and ratio_v[i] >= 1.0:
                exit_now = True

            if valid_v[i] and close[i] < sma_v[i]:
                exit_now = True

            if bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits