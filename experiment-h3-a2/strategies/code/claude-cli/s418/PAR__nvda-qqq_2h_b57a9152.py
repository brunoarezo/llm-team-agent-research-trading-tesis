import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "min_dislocacion_bps": (10, 150, "int"),
    "hold_max": (2, 20, "int"),
}


def _log_ratio_zscore(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]
    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    sigma = log_ratio.rolling(window=ventana, min_periods=ventana).std().shift(1)

    log_ratio_prev = log_ratio.shift(1)
    z = (log_ratio_prev - media) / sigma

    desviacion_bps = (log_ratio_prev - media) * 10000.0

    return log_ratio, log_ratio_prev, media, sigma, z, desviacion_bps


def indicators(df_a, df_b, ventana, z_entrada, z_salida, min_dislocacion_bps, hold_max):
    log_ratio, log_ratio_prev, media, sigma, z, desviacion_bps = _log_ratio_zscore(
        df_a, df_b, ventana
    )

    idx = df_a.index.intersection(df_b.index)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio.reindex(idx)
    out["log_ratio_media"] = media.reindex(idx)
    out["log_ratio_sigma"] = sigma.reindex(idx)
    out["zscore"] = z.reindex(idx)
    out["dislocacion_bps"] = desviacion_bps.reindex(idx)

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, min_dislocacion_bps, hold_max):
    idx = df_a.index.intersection(df_b.index)

    log_ratio, log_ratio_prev, media, sigma, z, desviacion_bps = _log_ratio_zscore(
        df_a, df_b, ventana
    )

    z = z.reindex(idx)
    desviacion_bps = desviacion_bps.reindex(idx)

    valido = z.notna() & desviacion_bps.notna()

    # No abrir posiciones nuevas en la última barra de la sesión regular.
    dias = pd.Series(idx.date, index=idx)
    es_ultima_barra_sesion = dias != dias.shift(-1)
    es_ultima_barra_sesion = es_ultima_barra_sesion.fillna(True)
    no_es_cierre_sesion = ~es_ultima_barra_sesion

    dislocacion_suficiente = desviacion_bps.abs() >= float(min_dislocacion_bps)

    entradas_largo = (
        valido
        & (z < -z_entrada)
        & dislocacion_suficiente
        & no_es_cierre_sesion
    ).fillna(False)

    entradas_corto = (
        valido
        & (z > z_entrada)
        & dislocacion_suficiente
        & no_es_cierre_sesion
    ).fillna(False)

    salidas_largo_z = (valido & (z >= -z_salida)).fillna(False)
    salidas_corto_z = (valido & (z <= z_salida)).fillna(False)

    n = len(idx)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_z_arr = salidas_largo_z.to_numpy()
    salidas_corto_z_arr = salidas_corto_z.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salidas_largo_z_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_corto_z_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    # Evitar entradas cuando ya hay una salida simultanea en la misma barra
    # (no se puede entrar y salir en la misma barra para la misma direccion;
    # al estar controladas por el bucle de estado, no coinciden, pero se
    # fuerza exclusividad entre las cuatro series por seguridad).
    entradas_largo_final = entradas_largo_arr & ~entradas_corto_arr
    entradas_corto_final = entradas_corto_arr & ~entradas_largo_arr

    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)
    entradas_largo_out = pd.Series(entradas_largo_final, index=idx)
    entradas_corto_out = pd.Series(entradas_corto_final, index=idx)

    return entradas_largo_out, salidas_largo, entradas_corto_out, salidas_corto