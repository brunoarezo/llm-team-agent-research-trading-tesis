import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_inicio": (4, 6, "int"),        # 4=viernes, 5=sabado, 6=domingo (dayofweek)
    "hora_inicio": (18, 23, "int"),     # hora del tramo de baja actividad
    "hora_salida": (0, 9, "int"),       # hora de salida el lunes
    "ultimas_n": (3, 30, "int"),        # barras para medir volumen reciente vs mediana movil
    "k_stop": (1.0, 5.0, "float"),      # multiplo de ATR(14) para stop
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def indicators(df, dia_inicio, hora_inicio, hora_salida, ultimas_n, k_stop):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # ventana de baja actividad: desde (dia_inicio, hora_inicio) hasta antes del lunes hora_salida
    en_tramo_bajo = (
        (dow == dia_inicio) & (hour >= hora_inicio)
    ) | (
        dow > dia_inicio
    ) | (
        (dow == 0) & (hour < hora_salida)
    )

    barra_salida_lunes = (dow == 0) & (hour == hora_salida)

    volumen = df["volume"]
    vol_mediana_movil = volumen.rolling(window=200, min_periods=50).median()
    vol_reciente = volumen.rolling(window=ultimas_n, min_periods=1).mean()
    volumen_bajo = vol_reciente < vol_mediana_movil

    atr14 = _atr(df, 14)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["en_tramo_bajo"] = en_tramo_bajo.astype(float)
    out["barra_salida_lunes"] = barra_salida_lunes.astype(float)
    out["vol_mediana_movil"] = vol_mediana_movil
    out["vol_reciente"] = vol_reciente
    out["volumen_bajo"] = volumen_bajo.astype(float)
    out["atr14"] = atr14
    return out


def generate_signals(df, dia_inicio, hora_inicio, hora_salida, ultimas_n, k_stop):
    ind = indicators(df, dia_inicio, hora_inicio, hora_salida, ultimas_n, k_stop)

    en_tramo_bajo = ind["en_tramo_bajo"] > 0
    volumen_bajo = ind["volumen_bajo"] > 0
    barra_salida_lunes = ind["barra_salida_lunes"] > 0
    atr14 = ind["atr14"]

    # entrada: primera barra del tramo bajo (transicion False->True) con volumen bajo confirmado
    inicio_tramo = en_tramo_bajo & (~en_tramo_bajo.shift(1).fillna(False).astype(bool))
    entradas = inicio_tramo & volumen_bajo

    n = len(df)
    close = df["close"].to_numpy()
    entradas_arr = entradas.to_numpy()
    salida_lunes_arr = barra_salida_lunes.to_numpy()
    atr_arr = atr14.to_numpy()

    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    precio_entrada = np.nan
    atr_entrada = np.nan

    for i in range(n):
        if en_posicion:
            perdida = precio_entrada - close[i]
            stop_hit = (
                not math.isnan(atr_entrada)
                and atr_entrada > 0
                and perdida > k_stop * atr_entrada
            )
            if salida_lunes_arr[i] or stop_hit:
                salidas_arr[i] = True
                en_posicion = False
                precio_entrada = np.nan
                atr_entrada = np.nan

        if not en_posicion and entradas_arr[i]:
            en_posicion = True
            precio_entrada = close[i]
            atr_entrada = atr_arr[i]

    entradas_final = pd.Series(entradas_arr, index=df.index)
    salidas_final = pd.Series(salidas_arr, index=df.index)

    return entradas_final, salidas_final