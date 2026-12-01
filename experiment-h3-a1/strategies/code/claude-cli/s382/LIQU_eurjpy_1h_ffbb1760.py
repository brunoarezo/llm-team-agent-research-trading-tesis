import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "h_ini": (18, 23, "int"),
    "ancho": (2, 7, "int"),
    "periodo_ma": (12, 48, "int"),
    "periodo_vol": (60, 200, "int"),
    "z_umbral": (1.0, 2.5, "float"),
}


def _franja_mask(index, h_ini, ancho):
    horas = index.hour
    offsets = np.arange(ancho) 
    horas_franja = [(h_ini + o) % 24 for o in offsets]
    return pd.Series(horas, index=index).isin(horas_franja)


def indicators(df, h_ini, ancho, periodo_ma, periodo_vol, z_umbral):
    close = df["close"]

    ma = close.rolling(window=periodo_ma, min_periods=periodo_ma).mean()

    rets = close.pct_change()
    vol = rets.rolling(window=periodo_vol, min_periods=periodo_vol).std()

    desviacion = close - ma
    z = desviacion / (vol * close)
    z = z.replace([np.inf, -np.inf], np.nan)

    en_franja = _franja_mask(df.index, h_ini, ancho)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["vol"] = vol
    out["z"] = z
    out["en_franja"] = en_franja
    out["stop_umbral"] = -3.0
    out["entrada_umbral"] = -float(z_umbral)
    return out


def generate_signals(df, h_ini, ancho, periodo_ma, periodo_vol, z_umbral):
    ind = indicators(df, h_ini, ancho, periodo_ma, periodo_vol, z_umbral)
    close = df["close"]
    z = ind["z"]
    ma = ind["ma"]
    en_franja = ind["en_franja"]

    valido = z.notna() & ma.notna()

    entradas = (en_franja) & (z < -float(z_umbral)) & valido
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    hold_max = 6
    en_posicion = False
    barras_en_pos = 0

    z_vals = z.values
    close_vals = close.values
    ma_vals = ma.values
    entradas_vals = entradas.values

    salidas_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            cierre_actual = close_vals[i]
            ma_actual = ma_vals[i]
            z_actual = z_vals[i]

            condicion_recupera = (not math.isnan(ma_actual)) and cierre_actual >= ma_actual
            condicion_tiempo = barras_en_pos >= hold_max
            condicion_stop = (not math.isnan(z_actual)) and z_actual < -3.0

            if condicion_recupera or condicion_tiempo or condicion_stop:
                salidas_vals[i] = True
                en_posicion = False
                barras_en_pos = 0
                continue

        if (not en_posicion) and entradas_vals[i]:
            en_posicion = True
            barras_en_pos = 0

    salidas = pd.Series(salidas_vals, index=df.index)

    return entradas, salidas