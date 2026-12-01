import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hora_inicio_ventana": (12, 20, "int"),
    "hold_bars": (2, 12, "int"),
    "umbral_salida": (0.1, 0.8, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, hora_inicio_ventana, hold_bars, umbral_salida):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    horas = pd.Series(spread.index.hour, index=spread.index)
    en_ventana = (horas >= hora_inicio_ventana)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_ventana"] = en_ventana

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hora_inicio_ventana, hold_bars, umbral_salida):
    ind = indicators(df_a, df_b, ventana, umbral_z, hora_inicio_ventana, hold_bars, umbral_salida)

    z = ind["z"]
    en_ventana = ind["en_ventana"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valido = z.notna()

    señal_largo_bruta = (z < -umbral_z) & en_ventana & z_valido
    señal_corto_bruta = (z > umbral_z) & en_ventana & z_valido

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    largo_bruto = señal_largo_bruta.to_numpy()
    corto_bruto = señal_corto_bruta.to_numpy()

    ent_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        z_i = z_vals[i]
        z_ok = not np.isnan(z_i)

        if en_posicion == 1:
            barras_en_posicion += 1
            if barras_en_posicion >= hold_bars or (z_ok and abs(z_i) < umbral_salida):
                sal_l[i] = True
                en_posicion = 0
                barras_en_posicion = 0
        elif en_posicion == -1:
            barras_en_posicion += 1
            if barras_en_posicion >= hold_bars or (z_ok and abs(z_i) < umbral_salida):
                sal_c[i] = True
                en_posicion = 0
                barras_en_posicion = 0

        if en_posicion == 0:
            if largo_bruto[i]:
                ent_l[i] = True
                en_posicion = 1
                barras_en_posicion = 0
            elif corto_bruto[i]:
                ent_c[i] = True
                en_posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto