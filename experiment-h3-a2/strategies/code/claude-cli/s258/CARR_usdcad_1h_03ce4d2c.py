import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras_sesion": (10, 30, "int"),
    "pct_rango": (0.10, 0.60, "float"),
    "ma_largo": (30, 150, "int"),
    "hold_bars": (6, 30, "int"),
    "hora_entrada": (17, 22, "int"),
}


def _atr_agg(df, n_barras_sesion):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n_barras_sesion, min_periods=n_barras_sesion).sum()


def indicators(df, n_barras_sesion, pct_rango, ma_largo, hold_bars, hora_entrada):
    rango_agg = _atr_agg(df, n_barras_sesion)

    ventana = 250
    min_periodos = max(20, n_barras_sesion)
    rango_percentil = rango_agg.rolling(window=ventana, min_periods=min_periodos).quantile(pct_rango)

    ma = df["close"].rolling(window=ma_largo, min_periods=ma_largo).mean()

    es_hora_cierre = pd.Series(df.index.hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rango_agg"] = rango_agg
    out["rango_percentil"] = rango_percentil
    out["ma_largo"] = ma
    out["es_hora_cierre"] = es_hora_cierre
    return out


def generate_signals(df, n_barras_sesion, pct_rango, ma_largo, hold_bars, hora_entrada):
    ind = indicators(df, n_barras_sesion, pct_rango, ma_largo, hold_bars, hora_entrada)

    rango_contenido = ind["rango_agg"] <= ind["rango_percentil"]
    fondo_alcista = df["close"] > ind["ma_largo"]

    condiciones_validas = ind["rango_agg"].notna() & ind["rango_percentil"].notna() & ind["ma_largo"].notna()

    entradas = ind["es_hora_cierre"] & rango_contenido & fondo_alcista & condiciones_validas
    entradas = entradas.fillna(False)

    n = len(df)
    idx_entrada = np.flatnonzero(entradas.to_numpy())

    salidas = pd.Series(False, index=df.index)
    low_arr = df["low"].to_numpy()

    for i in idx_entrada:
        stop_nivel = low_arr[i]
        limite = min(i + hold_bars, n - 1)
        salida_idx = limite
        if limite > i:
            tramo = low_arr[i + 1 : limite + 1]
            rotos = np.flatnonzero(tramo < stop_nivel)
            if rotos.size > 0:
                salida_idx = i + 1 + rotos[0]
        salidas.iloc[salida_idx] = True

    return entradas, salidas