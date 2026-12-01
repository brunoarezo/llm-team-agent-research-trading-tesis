import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (4, 40, "int"),
    "filtro_disp": (0.8, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, filtro_disp):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    lookback_mediana = ventana * 4
    mediana_desv = desviacion.rolling(window=lookback_mediana, min_periods=lookback_mediana).median()

    dislocacion_ok = desviacion > (mediana_desv * filtro_disp)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["dislocacion_ok"] = dislocacion_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max, filtro_disp):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, filtro_disp)

    z = ind["z"]
    dislocacion_ok = ind["dislocacion_ok"].fillna(False)

    z_valido = z.notna()

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    dislocacion_vals = dislocacion_ok.values
    valido_vals = z_valido.values

    for i in range(len(df_a.index)):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]
        disloc = dislocacion_vals[i]

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if disloc and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif disloc and zi > umbral_z:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto