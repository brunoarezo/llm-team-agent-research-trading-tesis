import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "min_cruces": (2, 20, "int"),
    "hold_max": (5, 100, "int"),
}


def _residuo_y_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    residuo = log_a - log_b

    media = residuo.rolling(window=ventana, min_periods=ventana).mean()
    desv = residuo.rolling(window=ventana, min_periods=ventana).std()

    z = (residuo - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return residuo, media, desv, z


def _conteo_cruces(residuo, media, ventana):
    signo = np.sign(residuo - media)
    signo = signo.replace(0.0, np.nan).ffill()
    cambio = (signo != signo.shift(1)).astype(float)
    cambio[signo.isna() | signo.shift(1).isna()] = np.nan
    cruces = cambio.rolling(window=ventana, min_periods=ventana).sum()
    return cruces


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_cruces, hold_max):
    residuo, media, desv, z = _residuo_y_stats(df_a, df_b, ventana)
    cruces = _conteo_cruces(residuo, media, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["cruces"] = cruces
    out["umbral_z_entrada"] = umbral_z_entrada
    out["umbral_z_salida"] = umbral_z_salida
    out["min_cruces"] = float(min_cruces)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_cruces, hold_max):
    residuo, media, desv, z = _residuo_y_stats(df_a, df_b, ventana)
    cruces = _conteo_cruces(residuo, media, ventana)

    valido = z.notna() & cruces.notna()
    revierte = cruces >= min_cruces

    z_seguro = z.where(valido, 0.0)

    entradas_largo = valido & revierte & (z_seguro < -umbral_z_entrada)
    entradas_corto = valido & revierte & (z_seguro > umbral_z_entrada)

    # Exclusividad estricta por construcción (umbral > 0 y comparaciones opuestas
    # sobre el mismo valor de z hacen imposible que ambas sean True a la vez).

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_arr = z.to_numpy()
    valido_arr = valido.to_numpy()
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 1:
            barras_en_posicion += 1
            z_actual = z_arr[i]
            z_ok = valido_arr[i] and not np.isnan(z_actual)
            condicion_salida = (z_ok and abs(z_actual) < umbral_z_salida) or (
                barras_en_posicion >= hold_max
            )
            if condicion_salida:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
                continue
        elif posicion == -1:
            barras_en_posicion += 1
            z_actual = z_arr[i]
            z_ok = valido_arr[i] and not np.isnan(z_actual)
            condicion_salida = (z_ok and abs(z_actual) < umbral_z_salida) or (
                barras_en_posicion >= hold_max
            )
            if condicion_salida:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
                continue

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_posicion = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    entradas_largo = entradas_largo & ~salidas_largo
    entradas_corto = entradas_corto & ~salidas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto