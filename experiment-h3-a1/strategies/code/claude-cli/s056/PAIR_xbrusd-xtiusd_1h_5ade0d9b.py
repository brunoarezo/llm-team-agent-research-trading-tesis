import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "hora_entrada_viernes": (10, 23, "int"),
    "hora_entrada_semana": (0, 15, "int"),
    "hold_bars": (4, 72, "int"),
    "umbral_z": (0.0, 2.0, "float"),
}


def _preparar(df_a, df_b, ventana):
    # df_a = xbrusd (Brent), df_b = xtiusd (WTI)
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(a) - np.log(b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - media) / std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_movil": media,
            "std_movil": std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, hora_entrada_viernes, hora_entrada_semana, hold_bars, umbral_z):
    return _preparar(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, hora_entrada_viernes, hora_entrada_semana, hold_bars, umbral_z):
    ind = _preparar(df_a, df_b, ventana)
    idx = ind.index

    dow = idx.dayofweek.to_numpy()
    hour = idx.hour.to_numpy()
    z = ind["zscore"].to_numpy()

    n = len(idx)
    entra_largo = np.zeros(n, dtype=bool)
    sale_largo = np.zeros(n, dtype=bool)
    entra_corto = np.zeros(n, dtype=bool)
    sale_corto = np.zeros(n, dtype=bool)

    pos_viernes_abierta = False
    pos_semana_abierta = False
    barras_en_semana = 0
    dow_prev = -1  # solo información del pasado, nunca del futuro

    for i in range(n):
        dow_i = dow[i]
        hour_i = hour[i]
        z_i = z[i]
        z_ok = not np.isnan(z_i)

        salida_v = False
        salida_c = False

        # --- Cierre forzado de la pata de viernes antes del fin de semana ---
        # Se cierra en la propia barra del viernes a partir de la última hora
        # de la sesión (hora_i >= 23, usando solo el reloj de la barra actual);
        # como red de seguridad, si esa hora no existiera en los datos, se
        # cierra en la primera barra que ya no sea viernes, detectado
        # comparando con el día de la barra ANTERIOR (dato pasado, no futuro).
        if pos_viernes_abierta:
            ultima_barra_viernes = (dow_i == 4 and hour_i >= 23) or (dow_i != 4 and dow_prev == 4)
            if ultima_barra_viernes:
                salida_v = True
                pos_viernes_abierta = False

        # --- Cierre de la pata de inicio de semana ---
        if pos_semana_abierta and not salida_v:
            barras_en_semana += 1
            reversion = z_ok and (z_i <= 0.0)
            if barras_en_semana >= hold_bars or reversion:
                salida_c = True
                pos_semana_abierta = False

        entrada_l = False
        entrada_c = False

        # --- Entrada: spread barato el viernes -> largo el spread ---
        if (not pos_viernes_abierta) and (not salida_v) and (not salida_c):
            if dow_i == 4 and hour_i == hora_entrada_viernes and z_ok and z_i < -umbral_z:
                entrada_l = True
                pos_viernes_abierta = True

        # --- Entrada: spread caro a inicio de semana -> corto el spread ---
        if (not pos_semana_abierta) and (not salida_v) and (not salida_c) and (not entrada_l):
            if dow_i in (0, 1) and hour_i == hora_entrada_semana and z_ok and z_i > umbral_z:
                entrada_c = True
                pos_semana_abierta = True
                barras_en_semana = 0

        entra_largo[i] = entrada_l
        sale_largo[i] = salida_v
        entra_corto[i] = entrada_c
        sale_corto[i] = salida_c

        dow_prev = dow_i

    entradas_largo = pd.Series(entra_largo, index=idx)
    salidas_largo = pd.Series(sale_largo, index=idx)
    entradas_corto = pd.Series(entra_corto, index=idx)
    salidas_corto = pd.Series(sale_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto