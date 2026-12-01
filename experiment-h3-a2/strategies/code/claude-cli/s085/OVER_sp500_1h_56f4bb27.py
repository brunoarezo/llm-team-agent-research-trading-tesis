import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (2, 8, "int"),
    "atr_largo": (10, 40, "int"),
    "rango_mult": (0.4, 1.2, "float"),
    "hora_cierre": (14, 20, "int"),
    "hora_apertura": (2, 10, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, atr_largo, rango_mult, hora_cierre, hora_apertura):
    tr = _true_range(df)

    atr_corto = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_ref = tr.rolling(window=atr_largo, min_periods=atr_largo).mean()

    ratio = atr_corto / atr_ref.replace(0, np.nan)

    hora = df.index.hour
    es_cierre = pd.Series(hora == hora_cierre, index=df.index)
    es_apertura = pd.Series(hora == hora_apertura, index=df.index)

    contraccion = (ratio < rango_mult).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto
    out["atr_ref"] = atr_ref
    out["ratio_rango"] = ratio
    out["es_barra_cierre"] = es_cierre.astype(float)
    out["es_barra_apertura"] = es_apertura.astype(float)
    out["contraccion"] = contraccion
    return out


def generate_signals(df, atr_n, atr_largo, rango_mult, hora_cierre, hora_apertura):
    ind = indicators(df, atr_n, atr_largo, rango_mult, hora_cierre, hora_apertura)

    hora = df.index.hour
    es_cierre = hora == hora_cierre
    es_apertura = hora == hora_apertura

    ratio_valido = ind["ratio_rango"].notna()
    contraccion = ind["ratio_rango"] < rango_mult

    entries = pd.Series(es_cierre & ratio_valido.values & contraccion.values, index=df.index)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    hold_max = max(int(hora_apertura + (24 - hora_cierre)) + 4, 8)

    entry_positions = np.flatnonzero(entries.to_numpy())
    apertura_arr = np.asarray(es_apertura)

    for pos in entry_positions:
        limite = min(pos + hold_max, n - 1)
        salida_encontrada = None
        for j in range(pos + 1, limite + 1):
            if apertura_arr[j]:
                salida_encontrada = j
                break
        if salida_encontrada is None:
            salida_encontrada = limite
        exits.iloc[salida_encontrada] = True

    return entries, exits