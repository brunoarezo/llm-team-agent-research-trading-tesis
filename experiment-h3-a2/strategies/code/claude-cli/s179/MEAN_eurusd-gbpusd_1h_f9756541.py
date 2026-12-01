import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "velas_max_hold": (2, 20, "int"),
}


def _hora_utc(idx):
    return idx.hour


def _ventana_fix(hora):
    # Ventana de fijación de Londres [14:00, 16:00) UTC
    return (hora >= 14) & (hora < 16)


def _sesion_londres(hora):
    # Sesión de Londres aproximada [07:00, 16:00) UTC
    return (hora >= 7) & (hora < 16)


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, velas_max_hold):
    idx = df_a.index

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    hora = pd.Series(_hora_utc(idx), index=idx)
    en_ventana_fix = _ventana_fix(hora)
    en_sesion_londres = _sesion_londres(hora)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "z": z,
            "en_ventana_fix": en_ventana_fix,
            "en_sesion_londres": en_sesion_londres,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, velas_max_hold):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, velas_max_hold)
    idx = ind.index
    n = len(idx)

    z = ind["z"]
    en_ventana_fix = ind["en_ventana_fix"]
    en_sesion_londres = ind["en_sesion_londres"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Detección de fin de sesión de Londres: barra donde en_sesion_londres es True
    # y la siguiente barra ya no lo es (o es el final del histórico).
    sesion_vals = en_sesion_londres.values
    fin_sesion = np.zeros(n, dtype=bool)
    for i in range(n):
        if sesion_vals[i]:
            if i == n - 1 or not sesion_vals[i + 1]:
                fin_sesion[i] = True

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    valido = ~z.isna().values
    fix_vals = en_ventana_fix.values

    for i in range(n):
        z_i = z_vals[i]
        es_valido = valido[i]

        if en_posicion != 0:
            barras_en_posicion += 1

        salida_por_reversion = es_valido and abs(z_i) < umbral_z_salida
        salida_por_tiempo = barras_en_posicion >= velas_max_hold
        salida_por_fin_sesion = fin_sesion[i]

        if en_posicion == 1:
            if salida_por_reversion or salida_por_tiempo or salida_por_fin_sesion:
                salidas_largo.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0
        elif en_posicion == -1:
            if salida_por_reversion or salida_por_tiempo or salida_por_fin_sesion:
                salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0

        # Las entradas sólo se evalúan en barras dentro de la ventana de fijación,
        # y sólo si estamos planos (evita solapar entradas con la propia salida de esta barra).
        if en_posicion == 0 and es_valido and fix_vals[i]:
            if z_i < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                en_posicion = 1
                barras_en_posicion = 0
            elif z_i > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                en_posicion = -1
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto