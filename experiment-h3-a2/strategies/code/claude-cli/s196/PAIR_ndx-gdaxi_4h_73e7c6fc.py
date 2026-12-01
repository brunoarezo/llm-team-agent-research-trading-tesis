import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Cruces de umbral de entrada respecto a la barra previa
    cruza_abajo = (z < -umbral_entrada) & (z_prev >= -umbral_entrada)
    cruza_arriba = (z > umbral_entrada) & (z_prev <= umbral_entrada)

    valido = z.notna() & z_prev.notna()
    cruza_abajo = cruza_abajo & valido
    cruza_arriba = cruza_arriba & valido

    z_vals = z.to_numpy()
    cruza_abajo_vals = cruza_abajo.to_numpy()
    cruza_arriba_vals = cruza_arriba.to_numpy()
    valido_vals = valido.to_numpy()

    ent_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z_i = z_vals[i]

        if posicion == 0:
            if valido_vals[i] and cruza_abajo_vals[i]:
                ent_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido_vals[i] and cruza_arriba_vals[i]:
                ent_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if not np.isnan(z_i):
                if posicion == 1:
                    if abs(z_i) <= umbral_salida or barras_en_pos >= max_barras:
                        sal_largo[i] = True
                        posicion = 0
                        barras_en_pos = 0
                elif posicion == -1:
                    if abs(z_i) <= umbral_salida or barras_en_pos >= max_barras:
                        sal_corto[i] = True
                        posicion = 0
                        barras_en_pos = 0
            else:
                if barras_en_pos >= max_barras:
                    if posicion == 1:
                        sal_largo[i] = True
                    elif posicion == -1:
                        sal_corto[i] = True
                    posicion = 0
                    barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto