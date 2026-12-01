import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 80, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_cap):
    # df_a = usdcad, df_b = audusd
    y = -np.log(df_a["close"])
    x = np.log(df_b["close"])

    y_mean = y.rolling(ventana).mean()
    y_std = y.rolling(ventana).std()
    x_mean = x.rolling(ventana).mean()
    x_std = x.rolling(ventana).std()

    y_norm = (y - y_mean) / y_std
    x_norm = (x - x_mean) / x_std

    diff = y_norm - x_norm

    diff_mean = diff.rolling(ventana).mean()
    diff_std = diff.rolling(ventana).std()
    z = (diff - diff_mean) / diff_std

    # ventana corta para volatilidad realizada de cada pata
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    vent_corta = max(int(ventana / 4), 2)

    vol_a_corta = ret_a.rolling(vent_corta).std()
    vol_b_corta = ret_b.rolling(vent_corta).std()

    vol_a_mediana = vol_a_corta.rolling(ventana).median()
    vol_b_mediana = vol_b_corta.rolling(ventana).median()

    regimen_ok = (vol_a_corta <= vol_cap * vol_a_mediana) & (
        vol_b_corta <= vol_cap * vol_b_mediana
    )

    out = pd.DataFrame(index=df_a.index)
    out["y_norm"] = y_norm
    out["x_norm"] = x_norm
    out["diff"] = diff
    out["diff_mean"] = diff_mean
    out["diff_std"] = diff_std
    out["z"] = z
    out["vol_a_corta"] = vol_a_corta
    out["vol_b_corta"] = vol_b_corta
    out["vol_a_mediana"] = vol_a_mediana
    out["vol_b_mediana"] = vol_b_mediana
    out["regimen_ok"] = regimen_ok
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_cap):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_cap)
    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    ok_vals = regimen_ok.values

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0
    barras_extremo = 0  # contador de barras consecutivas en zona extrema sin recuperar

    for i in range(n):
        zi = z_vals[i]
        oki = ok_vals[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            # buscar entrada
            if zi <= -z_entrada and oki:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
                barras_extremo = 0
            elif zi >= z_entrada and oki:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
                barras_extremo = 0
        elif estado == 1:
            barras_en_pos += 1
            if zi <= -3.5:
                barras_extremo += 1
            else:
                barras_extremo = 0

            salir = False
            if zi >= -z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif barras_extremo > hold_max / 2:
                salir = True

            if salir:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
                barras_extremo = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi >= 3.5:
                barras_extremo += 1
            else:
                barras_extremo = 0

            salir = False
            if zi <= z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif barras_extremo > hold_max / 2:
                salir = True

            if salir:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0
                barras_extremo = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto