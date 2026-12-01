import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barra_entrada": (1, 4, "int"),
    "umbral_debilidad": (0.003, 0.02, "float"),
    "media_barras": (10, 40, "int"),
    "hold_bars": (2, 8, "int"),
    "tp_atr": (0.5, 3.0, "float"),
}


def indicators(df, barra_entrada, umbral_debilidad, media_barras, hold_bars, tp_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    dia = df.index.normalize()
    dia_cambio = pd.Series(dia, index=df.index) != pd.Series(dia, index=df.index).shift(1)

    primera_apertura = open_.where(dia_cambio).ffill()
    cierre_prev_cerrado = close.shift(1).where(dia_cambio).ffill()
    apertura_prev_cerrada = primera_apertura.shift(1).where(dia_cambio).ffill()

    ret_sesion_previa = (cierre_prev_cerrado / apertura_prev_cerrada) - 1.0

    media_precio = close.rolling(media_barras, min_periods=media_barras).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(media_barras, min_periods=media_barras).mean()

    barra_del_dia = dia_cambio.astype(int)
    idx_dentro_dia = pd.Series(np.nan, index=df.index)
    contador = 0
    contador_vals = []
    for cambio in dia_cambio:
        if cambio:
            contador = 0
        else:
            contador += 1
        contador_vals.append(contador)
    barra_num = pd.Series(contador_vals, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_sesion_previa"] = ret_sesion_previa
    out["media_precio"] = media_precio
    out["atr"] = atr
    out["barra_num"] = barra_num
    out["tp_nivel"] = media_precio + tp_atr * atr
    return out


def generate_signals(df, barra_entrada, umbral_debilidad, media_barras, hold_bars, tp_atr):
    ind = indicators(df, barra_entrada, umbral_debilidad, media_barras, hold_bars, tp_atr)
    close = df["close"]
    dia = df.index.normalize()
    dia_series = pd.Series(dia, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    es_dia_objetivo = (dow == 1) | (dow == 2)  # martes=1, miercoles=2
    es_barra_entrada = ind["barra_num"] == barra_entrada
    debilidad = ind["ret_sesion_previa"] < -umbral_debilidad
    descuento = close < ind["media_precio"]

    entries = (
        es_dia_objetivo
        & es_barra_entrada
        & debilidad
        & descuento
        & ind["media_precio"].notna()
        & ind["ret_sesion_previa"].notna()
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.where(entries.values)[0]
    dia_arr = dia_series.values

    for pos in entry_idx_positions:
        dia_de_entrada = dia_arr[pos]
        salida_pos = pos + hold_bars
        # limitar al final de la sesion del mismo dia: buscar el último índice del mismo día
        limite_pos = pos
        j = pos
        while j < n and dia_arr[j] == dia_de_entrada:
            limite_pos = j
            j += 1
        salida_pos_final = min(salida_pos, limite_pos)
        if salida_pos_final >= n:
            salida_pos_final = n - 1
        # salida anticipada por take profit dentro del tramo [pos+1, salida_pos_final]
        salida_marcada = False
        for k in range(pos + 1, salida_pos_final + 1):
            if dia_arr[k] != dia_de_entrada:
                break
            if close.iloc[k] > ind["tp_nivel"].iloc[k]:
                exits.iloc[k] = True
                salida_marcada = True
                break
        if not salida_marcada:
            exits.iloc[salida_pos_final] = True

    return entries, exits