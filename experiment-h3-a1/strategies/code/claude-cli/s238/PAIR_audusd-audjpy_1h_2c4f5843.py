import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_b - log_a  # log(audjpy) - log(audusd) = log(usdjpy)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    desv_mediana = desv.rolling(window=100, min_periods=100).median()

    return r, media, desv, z, desv_mediana


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    r, media, desv, z, desv_mediana = _spread_stats(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = r
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["desv_mediana100"] = desv_mediana
    out["regimen_activo"] = desv > desv_mediana

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    regimen_activo = ind["regimen_activo"].fillna(False)
    valido = z.notna()

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    ok_vals = (valido & regimen_activo).values

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        ok = ok_vals[i]

        if posicion == 0:
            if ok and zi > entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif ok and zi < -entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir_z = (not np.isnan(zi)) and zi <= exit_z
            salir_tiempo = barras_en_posicion >= hold_max
            if salir_z or salir_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir_z = (not np.isnan(zi)) and zi >= -exit_z
            salir_tiempo = barras_en_posicion >= hold_max
            if salir_z or salir_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto