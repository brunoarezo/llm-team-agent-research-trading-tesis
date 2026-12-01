import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "hold_max": (12, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    # Filtro de régimen: la volatilidad del spread debe superar su propia
    # mediana histórica reciente (solo con vol_n barras usamos vol_n = ventana*3
    # para no añadir un parámetro extra que no cambie el comportamiento base).
    vol_n = max(ventana * 3, ventana + 1)
    desv_mediana = desv.rolling(window=vol_n, min_periods=ventana).median()
    regimen_activo = desv > desv_mediana

    # Filtro horario: evitar apertura en ventana de baja liquidez fin de sesión NY (21:00-23:00 UTC)
    horas = pd.Series(idx.hour, index=idx)
    hora_baja_liquidez = (horas >= 21) & (horas < 23)

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["regimen_activo"] = regimen_activo
    out["hora_baja_liquidez"] = hora_baja_liquidez

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, hold_max)
    idx = ind.index

    z = ind["z"]
    regimen_activo = ind["regimen_activo"].fillna(False)
    hora_baja_liquidez = ind["hora_baja_liquidez"].fillna(False)

    valido = z.notna() & regimen_activo & (~hora_baja_liquidez)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Estado: 0 = sin posicion, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_posicion = 0

    z_vals = z.values
    valido_vals = valido.values

    for i in range(len(idx)):
        zi = z_vals[i]
        es_valido = valido_vals[i]

        if estado == 0:
            if es_valido:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    estado = 1
                    barras_en_posicion = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    estado = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if not math.isnan(zi):
                if estado == 1:
                    salir = (zi > -umbral_salida) or (barras_en_posicion >= hold_max) or (zi < -umbral_stop)
                    if salir:
                        salidas_largo.iloc[i] = True
                        estado = 0
                        barras_en_posicion = 0
                elif estado == -1:
                    salir = (zi < umbral_salida) or (barras_en_posicion >= hold_max) or (zi > umbral_stop)
                    if salir:
                        salidas_corto.iloc[i] = True
                        estado = 0
                        barras_en_posicion = 0
            else:
                # sin dato de z: forzamos salida por seguridad si excede hold_max
                if barras_en_posicion >= hold_max:
                    if estado == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    estado = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto