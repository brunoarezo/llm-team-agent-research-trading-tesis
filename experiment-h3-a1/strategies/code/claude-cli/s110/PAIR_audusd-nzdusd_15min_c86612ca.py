import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "impulso_n": (2, 10, "int"),
    "frac_reciente": (0.3, 0.9, "float"),
    "hold_max": (5, 50, "int"),
}

UMBRAL_SALIDA_Z = 0.3


def indicators(df_a, df_b, ventana, z_entrada, impulso_n, frac_reciente, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    log_ratio = log_a - log_b

    media = log_ratio.rolling(ventana).mean()
    desv = log_ratio.rolling(ventana).std()
    z = (log_ratio - media) / desv

    desviacion_actual = log_ratio - media
    delta_reciente = log_ratio - log_ratio.shift(impulso_n)

    mismo_signo = np.sign(delta_reciente) == np.sign(desviacion_actual)
    magnitud_ok = delta_reciente.abs() >= (frac_reciente * desviacion_actual.abs())
    frac_condicion = mismo_signo & magnitud_ok

    vol_a_media = df_a["volume"].rolling(ventana).mean()
    vol_b_media = df_b["volume"].rolling(ventana).mean()
    tics_activos = (df_a["volume"] > vol_a_media) & (df_b["volume"] > vol_b_media)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "z": z,
            "desviacion_actual": desviacion_actual,
            "delta_reciente": delta_reciente,
            "frac_condicion": frac_condicion,
            "vol_a_media": vol_a_media,
            "vol_b_media": vol_b_media,
            "tics_activos": tics_activos,
        },
        index=log_ratio.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, impulso_n, frac_reciente, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, impulso_n, frac_reciente, hold_max)

    z_vals = ind["z"].to_numpy()
    frac_vals = ind["frac_condicion"].to_numpy()
    tics_vals = ind["tics_activos"].to_numpy()

    idx = ind.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = (not np.isnan(zi)) and bool(frac_vals[i]) and bool(tics_vals[i])

        if posicion == 0:
            if valido and zi < -z_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > z_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cierre_por_tiempo = barras_en_pos >= hold_max
            cierre_por_reversion = (not np.isnan(zi)) and abs(zi) < UMBRAL_SALIDA_Z

            if posicion == 1 and (cierre_por_reversion or cierre_por_tiempo):
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (cierre_por_reversion or cierre_por_tiempo):
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto