import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "conc_min": (1.3, 4.0, "float"),
}

K_BARRAS = 3
HORA_INI = 7
HORA_FIN = 20


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, z_stop, conc_min):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)

    media = s.rolling(ventana_z, min_periods=ventana_z).mean()
    desv = s.rolling(ventana_z, min_periods=ventana_z).std()
    z = (s - media) / desv

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ret_a_k = (log_a - log_a.shift(K_BARRAS)).abs()
    ret_b_k = (log_b - log_b.shift(K_BARRAS)).abs()

    mayor = pd.concat([ret_a_k, ret_b_k], axis=1).max(axis=1)
    menor = pd.concat([ret_a_k, ret_b_k], axis=1).min(axis=1)
    ratio_conc = mayor / menor.replace(0.0, np.nan)

    hora = pd.Series(idx.hour, index=idx)
    en_horario = (hora >= HORA_INI) & (hora <= HORA_FIN)

    concentracion_ok = ratio_conc > conc_min

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media_movil"] = media
    out["desv_movil"] = desv
    out["z_score"] = z
    out["ret_a_k"] = ret_a_k
    out["ret_b_k"] = ret_b_k
    out["ratio_concentracion"] = ratio_conc
    out["concentracion_ok"] = concentracion_ok
    out["en_horario"] = en_horario
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    out["z_stop"] = z_stop

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, z_stop, conc_min):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, z_stop, conc_min)

    z = ind["z_score"]
    condicion_base = ind["concentracion_ok"] & ind["en_horario"] & z.notna()

    entradas_largo = condicion_base & (z < -umbral_z)
    entradas_corto = condicion_base & (z > umbral_z)

    salidas_largo = (z.abs() < umbral_salida) | (z < -z_stop)
    salidas_corto = (z.abs() < umbral_salida) | (z > z_stop)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    solapadas = entradas_largo & entradas_corto
    if solapadas.any():
        entradas_largo = entradas_largo & ~solapadas
        entradas_corto = entradas_corto & ~solapadas

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto