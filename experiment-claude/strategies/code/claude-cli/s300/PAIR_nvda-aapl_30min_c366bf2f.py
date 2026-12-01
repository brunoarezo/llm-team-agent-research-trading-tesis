import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx_comun = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx_comun].sort_index()
    close_b = close_b.loc[idx_comun].sort_index()

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv.replace(0, np.nan)

    # marca la primera barra de cada sesión (día) para excluirla del gap overnight
    dia = pd.Series(idx_comun.date, index=idx_comun)
    primera_barra_sesion = dia != dia.shift(1)

    out = pd.DataFrame(index=idx_comun)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["primera_barra_sesion"] = primera_barra_sesion

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    valido = z.notna() & (~ind["primera_barra_sesion"])

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values
    n = len(z_vals)

    for i in range(n):
        zi = z_vals[i]
        ok = valido_vals[i]

        if en_largo:
            barras_en_pos += 1
            if not ok:
                continue
            if zi > -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if not ok:
                continue
            if zi < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        if not ok:
            continue

        if zi < -umbral_entrada:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif zi > umbral_entrada:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto