import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "confirmacion_barras": (2, 6, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                confirmacion_barras, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    spread_prev = spread.shift(1)
    subiendo = spread > spread_prev
    bajando = spread < spread_prev

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["subiendo"] = subiendo
    out["bajando"] = bajando

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                       confirmacion_barras, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                      confirmacion_barras, hold_max)

    z = ind["z"]
    spread = ind["spread"]

    n = len(spread)
    idx = spread.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Confirmación: el spread deja de caer (para entrar largo, spread barato)
    # o deja de subir (para entrar corto, spread caro) durante
    # 'confirmacion_barras' barras consecutivas ya cerradas.
    dejo_de_caer = pd.Series(True, index=idx)
    dejo_de_subir = pd.Series(True, index=idx)
    for k in range(confirmacion_barras):
        dejo_de_caer = dejo_de_caer & (spread > spread.shift(1 + k))
        dejo_de_subir = dejo_de_subir & (spread < spread.shift(1 + k))

    z_valid = z.notna()

    cond_largo = z_valid & (z < -umbral_z_entrada) & dejo_de_caer
    cond_corto = z_valid & (z > umbral_z_entrada) & dejo_de_subir

    # Exclusividad estructural: si por algún borde ambas condiciones
    # coincidieran, se descartan las dos (no debería ocurrir por los signos
    # opuestos del umbral, pero se blinda explícitamente).
    conflicto = cond_largo & cond_corto
    cond_largo = cond_largo & ~conflicto
    cond_corto = cond_corto & ~conflicto

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_largo_vals = cond_largo.values
    cond_corto_vals = cond_corto.values

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if cond_largo_vals[i]:
                posicion = 1
                barras_en_pos = 1
                ent_l[i] = True
            elif cond_corto_vals[i]:
                posicion = -1
                barras_en_pos = 1
                ent_c[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi) and abs(zi) < umbral_z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi) and abs(zi) < umbral_z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto