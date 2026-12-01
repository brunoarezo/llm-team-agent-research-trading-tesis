import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_pct": (30, 250, "int"),
    "pct_rango": (0.80, 0.99, "float"),
    "recuperacion_min": (0.1, 0.6, "float"),
    "ma_salida": (3, 30, "int"),
    "hold_max": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, ventana_pct, pct_rango, recuperacion_min, ma_salida, hold_max):
    tr = _true_range(df)

    # Percentil rolling del rango verdadero, usando solo barras cerradas
    # pasadas (shift(1) excluye la barra actual del cálculo del umbral).
    tr_umbral = tr.shift(1).rolling(ventana_pct, min_periods=ventana_pct).quantile(pct_rango)

    rango_barra = df["high"] - df["low"]
    pos_cierre = (df["close"] - df["low"]) / rango_barra.replace(0, np.nan)

    retorno_barra = df["close"] - df["open"]
    retorno_3b = df["close"] - df["close"].shift(3)

    ma_sal = df["close"].rolling(ma_salida, min_periods=ma_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["tr_umbral"] = tr_umbral
    out["pos_cierre"] = pos_cierre
    out["retorno_barra"] = retorno_barra
    out["retorno_3b"] = retorno_3b
    out["ma_salida"] = ma_sal
    return out


def generate_signals(df, ventana_pct, pct_rango, recuperacion_min, ma_salida, hold_max):
    ind = indicators(df, ventana_pct, pct_rango, recuperacion_min, ma_salida, hold_max)

    expansion_extrema = ind["tr"] >= ind["tr_umbral"]
    cierre_negativo = ind["retorno_barra"] < 0
    recuperacion_ok = ind["pos_cierre"] >= recuperacion_min
    momentum_bajista = ind["retorno_3b"] < 0

    entradas = (
        expansion_extrema
        & cierre_negativo
        & recuperacion_ok
        & momentum_bajista
    ).fillna(False)

    cierre_sobre_ma = df["close"] > ind["ma_salida"]

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    entradas_valores = entradas.to_numpy()
    cierre_sobre_ma_valores = cierre_sobre_ma.to_numpy()
    salidas_valores = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if cierre_sobre_ma_valores[i] or barras_en_posicion >= hold_max:
                salidas_valores[i] = True
                en_posicion = False
                barras_en_posicion = 0
            continue

        if entradas_valores[i]:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas_valores, index=df.index)

    return entradas, salidas