import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_fin_asia": (6, 10, "int"),
    "umbral_atr": (0.05, 1.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
}


def _sesion_asiatica_info(df, hora_fin_asia):
    """
    Para cada barra construye:
      - apertura_tokio: precio de open de la barra en que empieza la sesión
        asiática del día (hora 0, referencia fija de apertura de Tokio).
      - cierre_asia: precio de close de la barra que cierra la sesión
        asiática (hora == hora_fin_asia).
      - minimo_asia: mínimo de low entre la apertura de Tokio y el cierre
        de la sesión asiática (incluida), del mismo día.
    Todo calculado solo con información ya disponible al cierre de cada
    barra (sin mirar al futuro).
    """
    idx = df.index
    fecha = idx.normalize()
    hora = idx.hour

    # Apertura de Tokio: primera barra de cada día (hora 0 en el timeframe 1h
    # ya viene alineada). Tomamos el open de la barra hora==0.
    es_apertura_tokio = hora == 0
    apertura_tokio_serie = df["open"].where(es_apertura_tokio)
    # Propagar hacia adelante dentro del mismo día
    apertura_tokio = apertura_tokio_serie.groupby(fecha).ffill()

    # Mínimo acumulado de low desde la apertura de Tokio dentro del día
    low_desde_apertura = df["low"].groupby(fecha).cummin()

    # Marca de la barra de cierre de sesión asiática
    es_cierre_asia = hora == hora_fin_asia

    # Valor de cierre de esa barra, propagado hacia adelante durante el resto
    # del día (así queda "fijado" para las barras siguientes, que es cuando
    # se usa: la condición de entrada se evalúa en la barra SIGUIENTE al
    # cierre de sesión, nunca en la misma barra de cierre).
    cierre_asia_en_marca = df["close"].where(es_cierre_asia)
    cierre_asia = cierre_asia_en_marca.groupby(fecha).ffill()

    minimo_asia_en_marca = low_desde_apertura.where(es_cierre_asia)
    minimo_asia = minimo_asia_en_marca.groupby(fecha).ffill()

    return apertura_tokio, cierre_asia, minimo_asia, es_cierre_asia


def indicators(df, hora_fin_asia, umbral_atr, atr_n, hold_bars):
    apertura_tokio, cierre_asia, minimo_asia, es_cierre_asia = _sesion_asiatica_info(
        df, hora_fin_asia
    )

    # r_asia: retorno de la sesión asiática ya cerrada (open Tokio -> close
    # de la barra de fin de sesión). Queda fijo (ffill) hasta el próximo
    # cierre de sesión.
    r_asia = (cierre_asia / apertura_tokio) - 1.0

    # ATR calculado sobre barras diarias previas (resample a diario, usando
    # solo días ya completos, shift(1) para no usar el día en curso).
    high_d = df["high"].resample("1D").max()
    low_d = df["low"].resample("1D").min()
    close_d = df["close"].resample("1D").last()
    prev_close_d = close_d.shift(1)

    tr_d = pd.concat(
        [
            (high_d - low_d),
            (high_d - prev_close_d).abs(),
            (low_d - prev_close_d).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_d = tr_d.rolling(atr_n, min_periods=atr_n).mean()
    # Se usa el ATR del día anterior ya cerrado (evita usar el TR del propio
    # día en curso, que incluiría barras futuras dentro del día).
    atr_d_prev = atr_d.shift(1)

    fecha = df.index.normalize()
    atr_en_barras = fecha.map(atr_d_prev)
    atr = pd.Series(atr_en_barras, index=df.index)

    umbral_movimiento = umbral_atr * atr

    out = pd.DataFrame(index=df.index)
    out["r_asia"] = r_asia
    out["atr_diario_prev"] = atr
    out["umbral_movimiento"] = umbral_movimiento
    out["minimo_asia"] = minimo_asia
    out["es_cierre_asia"] = es_cierre_asia.astype(int)
    return out


def generate_signals(df, hora_fin_asia, umbral_atr, atr_n, hold_bars):
    ind = indicators(df, hora_fin_asia, umbral_atr, atr_n, hold_bars)

    r_asia = ind["r_asia"]
    umbral_movimiento = ind["umbral_movimiento"]
    minimo_asia = ind["minimo_asia"]
    es_cierre_asia = ind["es_cierre_asia"].astype(bool)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    # La barra de entrada candidata es la SIGUIENTE a la barra que marca el
    # cierre de sesión asiática (es_cierre_asia desplazada un lugar).
    es_barra_post_cierre = es_cierre_asia.shift(1, fill_value=False)

    condicion_magnitud = r_asia.shift(1) > umbral_movimiento.shift(1)
    condicion_datos_validos = (
        r_asia.shift(1).notna() & umbral_movimiento.shift(1).notna()
    )

    entradas = es_barra_post_cierre & condicion_magnitud & condicion_datos_validos

    # minimo_asia de referencia para la salida: el vigente en la barra de
    # entrada (fijado en el cierre de la sesión asiática previa).
    minimo_asia_ref = minimo_asia.shift(1)

    en_posicion = False
    barras_en_posicion = 0
    min_ref_actual = np.nan

    entradas_arr = entradas.to_numpy()
    minimo_ref_arr = minimo_asia_ref.to_numpy()
    low_arr = df["low"].to_numpy()

    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            condicion_tiempo = barras_en_posicion >= hold_bars
            condicion_stop = (
                not math.isnan(min_ref_actual) and low_arr[i] < min_ref_actual
            )
            if condicion_tiempo or condicion_stop:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                min_ref_actual = np.nan
                continue

        if not en_posicion and entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0
            min_ref_actual = minimo_ref_arr[i]

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas