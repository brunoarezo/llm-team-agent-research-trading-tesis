import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "barras_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, barras_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion.replace(0, np.nan)

    desv_percentil20 = desviacion.rolling(window=500, min_periods=ventana).quantile(0.20)

    vela_alcista_a = df_a["close"] > df_a["open"]
    vela_bajista_a = df_a["close"] < df_a["open"]

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["desv_percentil20"] = desv_percentil20
    out["desviacion_activa"] = desviacion > desv_percentil20
    out["vela_alcista_a"] = vela_alcista_a
    out["vela_bajista_a"] = vela_bajista_a

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, barras_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, barras_max)

    z = ind["z"]
    desviacion_activa = ind["desviacion_activa"].fillna(False)
    vela_alcista_a = ind["vela_alcista_a"]
    vela_bajista_a = ind["vela_bajista_a"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_valores = z.to_numpy()
    activa_valores = desviacion_activa.to_numpy()
    alcista_valores = vela_alcista_a.to_numpy()
    bajista_valores = vela_bajista_a.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        z_i = z_valores[i]

        if np.isnan(z_i):
            if en_largo:
                barras_en_pos += 1
            if en_corto:
                barras_en_pos += 1
            continue

        if en_largo:
            barras_en_pos += 1
            salir = (z_i > -z_salida) or (z_i <= -z_stop) or (barras_en_pos >= barras_max)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            salir = (z_i < z_salida) or (z_i >= z_stop) or (barras_en_pos >= barras_max)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        if not activa_valores[i]:
            continue

        condicion_largo = (z_i < -z_entrada) and alcista_valores[i]
        condicion_corto = (z_i > z_entrada) and bajista_valores[i]

        if condicion_largo and not condicion_corto:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif condicion_corto and not condicion_largo:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto