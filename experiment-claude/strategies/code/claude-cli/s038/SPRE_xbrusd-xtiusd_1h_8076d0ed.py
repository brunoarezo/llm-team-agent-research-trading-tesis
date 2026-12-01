import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_atribucion": (1.0, 3.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
}

_H_ATRIBUCION = 6
_MAX_BARRAS_POSICION = 48
_HORA_INICIO = 8
_HORA_FIN = 20


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_atribucion, umbral_stop):
    ventana = int(ventana)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    sigma = spread.rolling(ventana, min_periods=ventana).std()
    sigma_safe = sigma.replace(0.0, np.nan)
    z = (spread - media) / sigma_safe

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    sigma_a = ret_a.rolling(ventana, min_periods=ventana).std().replace(0.0, np.nan)
    sigma_b = ret_b.rolling(ventana, min_periods=ventana).std().replace(0.0, np.nan)

    r_a_h = log_a.diff(_H_ATRIBUCION)
    r_b_h = log_b.diff(_H_ATRIBUCION)

    zb = r_a_h / sigma_a
    zw = r_b_h / sigma_b

    abs_zb = zb.abs()
    abs_zw = zw.abs()
    max_leg = pd.concat([abs_zb, abs_zw], axis=1).max(axis=1)
    min_leg = pd.concat([abs_zb, abs_zw], axis=1).min(axis=1)

    umbral_atribucion_min = 0.5 * umbral_atribucion
    atribucion_ok = (max_leg > umbral_atribucion) & (min_leg < umbral_atribucion_min)

    hora = pd.Series(df_a.index.hour, index=df_a.index)
    ventana_horaria = (hora >= _HORA_INICIO) & (hora < _HORA_FIN)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["sigma_spread"] = sigma
    out["z"] = z
    out["zb"] = zb
    out["zw"] = zw
    out["max_leg"] = max_leg
    out["min_leg"] = min_leg
    out["atribucion_ok"] = atribucion_ok.astype(bool)
    out["ventana_horaria"] = ventana_horaria.astype(bool)
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_stop"] = umbral_stop
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_atribucion, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_atribucion, umbral_stop)

    idx = df_a.index
    n = len(idx)

    z = ind["z"].to_numpy()
    atribucion_ok = ind["atribucion_ok"].to_numpy()
    ventana_horaria = ind["ventana_horaria"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            puede_entrar = bool(atribucion_ok[i]) and bool(ventana_horaria[i])
            if puede_entrar and zi < -umbral_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif puede_entrar and zi > umbral_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            az = abs(zi)
            debe_salir = (az < umbral_salida) or (az > umbral_stop) or (barras_en_pos >= _MAX_BARRAS_POSICION)
            if debe_salir:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )