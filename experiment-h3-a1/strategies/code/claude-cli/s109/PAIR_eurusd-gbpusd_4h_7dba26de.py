import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    std = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / std
    ventana_larga = int(ventana * 4)
    std_mediana = std.rolling(window=ventana_larga, min_periods=ventana_larga).median()
    return s, media, std, z, std_mediana


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_mult, hold_max):
    s, media, std, z, std_mediana = _spread_stats(df_a, df_b, ventana)
    df = pd.DataFrame(index=df_a.index)
    df["spread"] = s
    df["media_spread"] = media
    df["std_spread"] = std
    df["z"] = z
    df["std_mediana"] = std_mediana
    df["vol_expandida"] = df["std_spread"] > (vol_mult * df["std_mediana"])
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_mult, hold_max):
    s, media, std, z, std_mediana = _spread_stats(df_a, df_b, ventana)

    vol_ok = std <= (vol_mult * std_mediana)
    valido = z.notna() & std_mediana.notna() & vol_ok

    entradas_largo = valido & (z < -umbral_z)
    entradas_corto = valido & (z > umbral_z)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    entrada_largo_vals = entradas_largo.to_numpy()
    entrada_corto_vals = entradas_corto.to_numpy()
    salida_largo_vals = np.zeros(n, dtype=bool)
    salida_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo, -1 corto
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            cerrar = False
            if not np.isnan(zi) and abs(zi) < umbral_salida:
                cerrar = True
            elif barras_en_posicion >= hold_max:
                cerrar = True
            if cerrar:
                salida_largo_vals[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            cerrar = False
            if not np.isnan(zi) and abs(zi) < umbral_salida:
                cerrar = True
            elif barras_en_posicion >= hold_max:
                cerrar = True
            if cerrar:
                salida_corto_vals[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if entrada_largo_vals[i]:
                posicion = 1
                barras_en_posicion = 0
            elif entrada_corto_vals[i]:
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = entradas_largo & (~pd.Series(salida_largo_vals, index=df_a.index))
    entradas_corto = entradas_corto & (~pd.Series(salida_corto_vals, index=df_a.index))

    salidas_largo = pd.Series(salida_largo_vals, index=df_a.index)
    salidas_corto = pd.Series(salida_corto_vals, index=df_a.index)

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto