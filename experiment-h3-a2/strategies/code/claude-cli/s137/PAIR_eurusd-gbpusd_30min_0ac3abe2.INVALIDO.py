import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "disp_min": (0.0005, 0.02, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, disp_min, hold_max):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / sigma

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, disp_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, disp_min, hold_max)
    z = ind["z"]
    sigma = ind["sigma"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z.iloc[i]
        sigi = sigma.iloc[i]
        valido = pd.notna(zi) and pd.notna(sigi)

        if posicion == 0:
            if valido and sigi > disp_min:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if valido and abs(zi) < z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto