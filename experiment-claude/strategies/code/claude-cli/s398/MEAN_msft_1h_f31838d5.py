import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_media": (5, 40, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "pct_cierre": (0.1, 0.5, "float"),
    "hold_max": (1, 8, "int"),
}


def indicators(df, ventana_media, k_banda, pct_cierre, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_movil = close.rolling(ventana_media, min_periods=ventana_media).mean()
    retorno = close.pct_change()
    desviacion = retorno.rolling(ventana_media, min_periods=ventana_media).std()

    banda_inferior = media_movil - k_banda * desviacion * close

    rango = (high - low).replace(0, np.nan)
    posicion_en_rango = (close - low) / rango

    # Hora de cada barra, usando solo la marca de tiempo de la barra actual
    # (nunca comparando con barras futuras del mismo día).
    hora = df.index.hour
    minuto = df.index.minute
    hora_num = hora + minuto / 60.0

    # Horario típico de sesión regular US equities 09:30-16:00 en barras de 1h:
    # 09:30, 10:30, ..., 15:30 (7 barras). La primera y la última se identifican
    # por su propia hora de cierre (dato ya conocido en el instante de la barra),
    # no por comparación con barras futuras.
    es_primera_barra = pd.Series(np.isclose(hora_num, 9.5), index=df.index)
    es_ultima_barra = pd.Series(np.isclose(hora_num, 15.5), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["media_movil"] = media_movil
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["posicion_en_rango"] = posicion_en_rango
    out["es_primera_barra"] = es_primera_barra.astype(float)
    out["es_ultima_barra"] = es_ultima_barra.astype(float)
    return out


def generate_signals(df, ventana_media, k_banda, pct_cierre, hold_max):
    ind = indicators(df, ventana_media, k_banda, pct_cierre, hold_max)
    close = df["close"]

    media_movil = ind["media_movil"]
    banda_inferior = ind["banda_inferior"]
    posicion_en_rango = ind["posicion_en_rango"]
    es_primera_barra = ind["es_primera_barra"] > 0.5
    es_ultima_barra = ind["es_ultima_barra"] > 0.5

    datos_validos = media_movil.notna() & banda_inferior.notna() & posicion_en_rango.notna()

    condicion_desviacion = close < banda_inferior
    condicion_horario = (~es_primera_barra) & (~es_ultima_barra)
    condicion_cierre_debil = posicion_en_rango <= pct_cierre

    entrada_bruta = datos_validos & condicion_desviacion & condicion_horario & condicion_cierre_debil

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entrada_arr = entrada_bruta.to_numpy()
    cierre_arr = close.to_numpy()
    media_arr = media_movil.to_numpy()
    ultima_arr = es_ultima_barra.to_numpy()
    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            reversion = (not np.isnan(media_arr[i])) and (cierre_arr[i] > media_arr[i])
            forzado_tiempo = barras_en_posicion >= hold_max
            forzado_sesion = bool(ultima_arr[i])
            if reversion or forzado_tiempo or forzado_sesion:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entrada_arr[i]:
                entradas_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas