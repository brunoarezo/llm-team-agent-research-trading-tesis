import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "pct_bajo": (10.0, 35.0, "float"),
    "pct_alto": (65.0, 90.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n, pct_bajo, pct_alto, hold_bars):
    tr = _true_range(df)

    tr_pct_bajo = tr.rolling(n).quantile(pct_bajo / 100.0)
    tr_pct_alto = tr.rolling(n).quantile(pct_alto / 100.0)

    sma = df["close"].rolling(n).mean()

    rango_barra = df["high"] - df["low"]
    pos_en_rango = (df["close"] - df["low"]) / rango_barra.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["tr_pct_bajo"] = tr_pct_bajo
    out["tr_pct_alto"] = tr_pct_alto
    out["sma"] = sma
    out["pos_en_rango"] = pos_en_rango
    return out


def generate_signals(df, n, pct_bajo, pct_alto, hold_bars):
    ind = indicators(df, n, pct_bajo, pct_alto, hold_bars)

    contraccion = ind["true_range"] < ind["tr_pct_bajo"]
    cierre_mitad_superior = ind["pos_en_rango"] > 0.5
    sobre_media = df["close"] > ind["sma"]

    entries = (contraccion & cierre_mitad_superior & sobre_media).fillna(False)

    n_rows = len(df)
    exits = pd.Series(False, index=df.index)

    expansion = (ind["true_range"] > ind["tr_pct_alto"]).fillna(False)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        limite = min(pos + hold_bars, n_rows - 1)
        salida_pos = limite
        if pos + 1 <= limite:
            ventana = expansion.iloc[pos + 1 : limite + 1]
            expandida = ventana[ventana]
            if len(expandida) > 0:
                salida_pos = df.index.get_loc(expandida.index[0])
        exits.iloc[salida_pos] = True

    return entries, exits