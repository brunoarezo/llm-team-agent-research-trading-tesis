import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & z_prev.notna()

    # Entrada en largo del spread: cruce hacia abajo de -entry_z (spread barato)
    cruce_abajo = valid & (z < -entry_z) & (z_prev >= -entry_z)
    # Entrada en corto del spread: cruce hacia arriba de +entry_z (spread caro)
    cruce_arriba = valid & (z > entry_z) & (z_prev <= entry_z)

    entradas_largo = cruce_abajo & (~cruce_arriba)
    entradas_corto = cruce_arriba & (~cruce_abajo)

    # Salidas por reversión a la media: |z| <= exit_z
    salida_media = valid & (z.abs() <= exit_z)

    # Salidas por stop: para posición larga (entrada por z bajo), stop si z cae aun mas
    # por debajo de -stop_z; para posición corta, stop si z sube por encima de +stop_z.
    stop_largo = valid & (z < -stop_z)
    stop_corto = valid & (z > stop_z)

    salidas_largo = salida_media | stop_largo
    salidas_corto = salida_media | stop_corto

    # Corte de tiempo: se aplica a nivel de barras transcurridas desde la entrada,
    # reconstruyendo el estado de posición secuencialmente sin usar información futura.
    n = len(idx)
    en_largo = False
    en_corto = False
    barras_en_pos = 0

    el = entradas_largo.values.copy()
    sl = salidas_largo.values.copy()
    ec = entradas_corto.values.copy()
    sc = salidas_corto.values.copy()

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if barras_en_pos >= hold_max:
                sl[i] = True
        if en_corto:
            barras_en_pos += 1
            if barras_en_pos >= hold_max:
                sc[i] = True

        if en_largo and sl[i]:
            en_largo = False
            barras_en_pos = 0
        if en_corto and sc[i]:
            en_corto = False
            barras_en_pos = 0

        if not en_largo and not en_corto:
            if el[i]:
                en_largo = True
                barras_en_pos = 0
            elif ec[i]:
                en_corto = True
                barras_en_pos = 0
        else:
            # ya en posición: no se permiten nuevas entradas simultaneas
            el[i] = False
            ec[i] = False

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto