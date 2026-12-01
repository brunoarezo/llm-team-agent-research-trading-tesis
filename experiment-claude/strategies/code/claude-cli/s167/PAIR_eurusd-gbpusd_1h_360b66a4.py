import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "umbral_deriva": (0.1, 1.5, "float"),
    "max_barras": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_deriva, max_barras):
    ventana_larga = ventana * 2

    r = np.log(df_a["close"]) - np.log(df_b["close"])
    media_corta = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media_corta) / desv

    media_larga = r.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    diff_medias = (media_corta - media_larga).abs()
    umbral_deriva_abs = umbral_deriva * desv
    deriva_ok = (diff_medias < umbral_deriva_abs).fillna(False)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media_corta"] = media_corta
    out["desv"] = desv
    out["z"] = z
    out["media_larga"] = media_larga
    out["diff_medias"] = diff_medias
    out["umbral_deriva_abs"] = umbral_deriva_abs
    out["deriva_ok"] = deriva_ok
    out["nivel_entrada_largo"] = -umbral_entrada
    out["nivel_entrada_corto"] = umbral_entrada
    out["nivel_salida_largo"] = -umbral_salida
    out["nivel_salida_corto"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_deriva, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_deriva, max_barras)
    idx = ind.index
    n = len(idx)

    z_vals = ind["z"].to_numpy()
    ok_vals = ind["deriva_ok"].to_numpy()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    pos = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        zi = z_vals[i]
        if zi == zi:  # no es NaN
            oki = bool(ok_vals[i])
            long_entry_raw = (zi < -umbral_entrada) and oki
            short_entry_raw = (zi > umbral_entrada) and oki
            long_exit_raw = zi > -umbral_salida
            short_exit_raw = zi < umbral_salida
        else:
            long_entry_raw = False
            short_entry_raw = False
            long_exit_raw = False
            short_exit_raw = False

        hold_exceeded = pos != 0 and (i - entry_bar) >= max_barras
        prev_pos = pos

        # La salida de la posición abierta se evalúa primero, en la MISMA barra
        # en la que el z-score ya cruzó hacia el lado contrario: así un giro
        # directo (largo -> corto o viceversa) siempre cierra antes/junto con
        # la nueva entrada, nunca después.
        if pos == 1 and (long_exit_raw or hold_exceeded or short_entry_raw):
            salidas_largo.iloc[i] = True
            pos = 0
        elif pos == -1 and (short_exit_raw or hold_exceeded or long_entry_raw):
            salidas_corto.iloc[i] = True
            pos = 0

        if pos == 0:
            if long_entry_raw and prev_pos != 1:
                entradas_largo.iloc[i] = True
                pos = 1
                entry_bar = i
            elif short_entry_raw and prev_pos != -1:
                entradas_corto.iloc[i] = True
                pos = -1
                entry_bar = i

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto