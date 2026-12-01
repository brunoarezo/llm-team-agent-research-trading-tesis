import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "cierre_en_rango": (0.3, 0.9, "float"),
    "vent_vol": (3, 30, "int"),
    "umbral_vol": (0.3, 1.0, "float"),
    "hold_bars": (1, 4, "int"),
}


def _ultima_barra_dia_pasada(df):
    """
    Marca, usando solo información ya materializada, si la barra ANTERIOR
    (shift(1)) fue la última barra de su día de cotización. Se construye
    comparando la fecha de cada barra con la fecha de la barra siguiente
    (ambas ya ocurridas una vez que estamos parados en la barra actual,
    porque usamos shift(1) sobre la serie resultante), nunca mirando hacia
    el futuro desde la barra actual.
    """
    fechas = pd.Series(df.index.date, index=df.index)
    # fecha de la barra siguiente, comparada contra la propia -> esto usa
    # dato "futuro" respecto de esa barra, pero luego desplazamos TODO el
    # resultado un paso hacia adelante (shift(1)) antes de usarlo, de modo
    # que en la barra actual solo disponemos de información de barras
    # estrictamente pasadas.
    fecha_actual = fechas
    fecha_siguiente = fechas.shift(-1)
    fue_ultima = (fecha_actual != fecha_siguiente) & fecha_siguiente.notna()
    # Desplazamos: en la barra actual sabemos si la barra ANTERIOR fue la
    # última de su día (dato ya cerrado y pasado).
    fue_ultima_pasada = fue_ultima.shift(1).fillna(False).astype(bool)
    return fue_ultima_pasada


def indicators(df, cierre_en_rango, vent_vol, umbral_vol, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    es_ultima_barra_dia_prev = _ultima_barra_dia_pasada(df)

    rango_dia = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango_dia
    pos_en_rango = pos_en_rango.fillna(0.0)

    ret = np.log(close / close.shift(1))
    vol_realizada = ret.rolling(vent_vol, min_periods=vent_vol).std()
    cuantil_vol = vol_realizada.rolling(250, min_periods=50).quantile(umbral_vol)

    out = pd.DataFrame(index=df.index)
    out["es_ultima_barra_dia_prev"] = es_ultima_barra_dia_prev.astype(float)
    out["pos_en_rango"] = pos_en_rango
    out["vol_realizada"] = vol_realizada
    out["cuantil_vol"] = cuantil_vol
    return out


def generate_signals(df, cierre_en_rango, vent_vol, umbral_vol, hold_bars):
    ind = indicators(df, cierre_en_rango, vent_vol, umbral_vol, hold_bars)

    es_ultima_barra_dia_prev = ind["es_ultima_barra_dia_prev"] > 0.5
    pos_en_rango = ind["pos_en_rango"]
    vol_realizada = ind["vol_realizada"]
    cuantil_vol = ind["cuantil_vol"]

    cierre_fuerte = pos_en_rango >= cierre_en_rango
    vol_baja = vol_realizada <= cuantil_vol

    entries = (es_ultima_barra_dia_prev & cierre_fuerte & vol_baja).fillna(False)

    fechas = pd.Series(df.index.date, index=df.index)
    es_primera_barra_dia = (fechas != fechas.shift(1)).fillna(False)

    exits = pd.Series(False, index=df.index)
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    primera_arr = es_primera_barra_dia.to_numpy()

    for i in entry_idx:
        salida_hecha = False
        limite = min(i + 1 + hold_bars, n)
        for j in range(i + 1, limite):
            if primera_arr[j]:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha and limite - 1 >= i + 1:
            exits.iloc[limite - 1] = True

    return entries, exits