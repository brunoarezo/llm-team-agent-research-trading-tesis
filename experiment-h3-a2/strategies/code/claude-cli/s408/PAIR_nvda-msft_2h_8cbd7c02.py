import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_larga": (200, 800, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (8, 45, "int"),
    "pend_max": (0.0003, 0.003, "float"),
}


def _compute_core(df_a, df_b, vent_larga):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    min_periods = max(2, vent_larga // 2)
    media = r.rolling(window=vent_larga, min_periods=min_periods).mean()
    desv = r.rolling(window=vent_larga, min_periods=min_periods).std()

    z = (r - media) / desv.replace(0.0, np.nan)

    # Pendiente de la media de r por barra (usando diferencia simple, sin
    # mirar al futuro): valor absoluto de la variación de la media normalizado
    # por el tamaño de la ventana, para comparar con pend_max.
    pendiente = (media - media.shift(1)) / 1.0
    pendiente_abs = pendiente.abs()

    return r, media, desv, z, pendiente_abs


def indicators(df_a, df_b, vent_larga, z_entrada, z_salida, hold_max, pend_max):
    r, media, desv, z, pendiente_abs = _compute_core(df_a, df_b, vent_larga)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media_larga"] = media
    out["desv_larga"] = desv
    out["z"] = z
    out["pendiente_abs"] = pendiente_abs
    return out


def generate_signals(df_a, df_b, vent_larga, z_entrada, z_salida, hold_max, pend_max):
    r, media, desv, z, pendiente_abs = _compute_core(df_a, df_b, vent_larga)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    pend_vals = pendiente_abs.to_numpy()

    filtro_ok = (~np.isnan(pend_vals)) & (pend_vals < pend_max)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ent_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            # sin datos suficientes todavia; si hay posicion abierta, se sigue
            # contando el tiempo mantenido pero no se puede evaluar salida por z
            if en_largo or en_corto:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if en_largo:
                        sal_largo[i] = True
                        en_largo = False
                    elif en_corto:
                        sal_corto[i] = True
                        en_corto = False
                    barras_en_pos = 0
            continue

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                sal_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                sal_corto[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if filtro_ok[i]:
                if zi < -z_entrada:
                    ent_largo[i] = True
                    en_largo = True
                    barras_en_pos = 0
                elif zi > z_entrada:
                    ent_corto[i] = True
                    en_corto = True
                    barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto