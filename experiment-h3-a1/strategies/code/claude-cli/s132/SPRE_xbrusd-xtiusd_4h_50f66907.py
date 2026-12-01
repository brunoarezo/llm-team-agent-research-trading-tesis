import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 180, "int"),
    "z_entrada": (1.5, 3.0, "float"),
    "z_salida": (0.2, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (20, 120, "int"),
}


def _spread_z(df_a, df_b, ventana):
    d = (df_a["close"] - df_b["close"]) / df_b["close"]
    media = d.rolling(ventana, min_periods=ventana).mean()
    sigma = d.rolling(ventana, min_periods=ventana).std()
    z = (d - media) / sigma
    sigma_mediana = sigma.expanding(min_periods=ventana).median()
    return d, media, sigma, z, sigma_mediana


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    d, media, sigma, z, sigma_mediana = _spread_z(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["d"] = d
    out["media_d"] = media
    out["sigma_d"] = sigma
    out["z"] = z
    out["sigma_mediana"] = sigma_mediana
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    d, media, sigma, z, sigma_mediana = _spread_z(df_a, df_b, ventana)

    z_prev = z.shift(1)

    vol_min = 0.5
    regimen_ok = sigma >= (vol_min * sigma_mediana)

    primer_cruce_abajo = (z < -z_entrada) & (z_prev >= -z_entrada)
    primer_cruce_arriba = (z > z_entrada) & (z_prev <= z_entrada)

    entradas_largo = (primer_cruce_abajo & regimen_ok).fillna(False)
    entradas_corto = (primer_cruce_arriba & regimen_ok).fillna(False)

    n = len(df_a)
    z_vals = z.to_numpy()
    entrada_largo_arr = entradas_largo.to_numpy()
    entrada_corto_arr = entradas_corto.to_numpy()

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valida = not np.isnan(zi)

        if posicion != 0:
            barras_en_pos += 1
            salir = False
            if zi_valida:
                if abs(zi) <= z_salida:
                    salir = True
                elif posicion == 1 and zi <= -z_stop:
                    salir = True
                elif posicion == -1 and zi >= z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                continue

        if posicion == 0:
            if entrada_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entrada_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    entradas_largo = entradas_largo & (~pd.Series(salidas_largo, index=df_a.index)) & (~pd.Series(salidas_corto, index=df_a.index))
    entradas_corto = entradas_corto & (~pd.Series(salidas_largo, index=df_a.index)) & (~pd.Series(salidas_corto, index=df_a.index))

    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    solapan = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & (~solapan)
    entradas_corto = entradas_corto & (~solapan)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto