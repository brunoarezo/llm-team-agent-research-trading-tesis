import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (3, 20, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desviacion
    return spread, media, desviacion, zscore


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, desviacion, zscore = _spread_zscore(df_a, df_b, ventana)

    fecha = df_a.index.normalize()
    fecha_series = pd.Series(fecha, index=df_a.index)
    es_primera_barra_sesion = fecha_series.ne(fecha_series.shift(1))

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desviacion_spread"] = desviacion
    out["zscore"] = zscore
    out["es_primera_barra_sesion"] = es_primera_barra_sesion
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    zscore = ind["zscore"]
    es_primera_barra_sesion = ind["es_primera_barra_sesion"]
    fecha = df_a.index.normalize()
    fecha_series = pd.Series(fecha, index=df_a.index)
    es_ultima_barra_sesion = fecha_series.ne(fecha_series.shift(-1))
    es_ultima_barra_sesion.iloc[-1] = True

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = zscore.to_numpy()
    primera_barra_vals = es_primera_barra_sesion.to_numpy()
    ultima_barra_vals = es_ultima_barra_sesion.to_numpy()

    for i in range(n):
        z = z_vals[i]
        primera_barra = primera_barra_vals[i]
        ultima_barra = ultima_barra_vals[i]
        z_valido = not np.isnan(z)

        if posicion != 0:
            barras_en_posicion += 1
            debe_salir = False
            if z_valido and abs(z) <= umbral_salida:
                debe_salir = True
            if barras_en_posicion >= hold_max:
                debe_salir = True
            if ultima_barra:
                debe_salir = True

            if debe_salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                continue

        if posicion == 0 and z_valido and not primera_barra:
            if z < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto