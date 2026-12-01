import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla_n": (50, 300, "int"),
    "atr_n": (5, 30, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df, ancla_n, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Ancla larga: media móvil simple del cierre
    anchor_ma = close.rolling(window=ancla_n, min_periods=ancla_n).mean()

    # Rango verdadero (true range) y su media móvil (ATR simple)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Mediana móvil del ATR sobre las últimas 100 barras (ventana fija, causal)
    atr_median = atr.rolling(window=100, min_periods=100).median()

    out = pd.DataFrame(
        {
            "anchor_ma": anchor_ma,
            "true_range": tr,
            "atr": atr,
            "atr_median": atr_median,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ancla_n, atr_n, hold_max):
    ind = indicators(df, ancla_n, atr_n, hold_max)
    close = df["close"]

    above_anchor = close > ind["anchor_ma"]
    contraction = ind["atr"] < ind["atr_median"]

    entries = (above_anchor & contraction).fillna(False)

    # Salida estructural: pérdida del ancla larga
    ma_exit = (close < ind["anchor_ma"]).fillna(False)

    # Salida temporal: máximo de barras en posición desde la última entrada,
    # calculada de forma causal (solo con entradas ya observadas hasta la barra actual).
    n = len(df)
    idx = np.arange(n)
    entry_idx_where = np.where(entries.values, idx, np.nan)
    last_entry_idx = pd.Series(entry_idx_where, index=df.index).ffill()

    has_entry = last_entry_idx.notna()
    bars_since_entry = pd.Series(np.nan, index=df.index)
    bars_since_entry[has_entry] = idx[has_entry.values] - last_entry_idx[has_entry].values

    time_exit = (bars_since_entry >= hold_max).fillna(False)

    exits = (ma_exit | time_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits