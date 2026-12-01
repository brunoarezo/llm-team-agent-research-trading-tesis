import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ancla": (100, 400, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.2, 1.2, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "espera_max": (3, 20, "int"),
}


def indicators(df_a, df_b, ancla, z_entrada, z_salida, z_stop, espera_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ancla, min_periods=ancla).mean()
    std = ratio.rolling(window=ancla, min_periods=ancla).std()

    z = (ratio - media) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ancla, z_entrada, z_salida, z_stop, espera_max):
    ind = indicators(df_a, df_b, ancla, z_entrada, z_salida, z_stop, espera_max)
    z = ind["z"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # Contador de barras consecutivas por encima del umbral de entrada,
    # calculado solo con información pasada (no futura).
    barras_sobre_umbral = np.zeros(n, dtype=int)
    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            barras_sobre_umbral[i] = 0
            continue
        if abs(zi) >= z_entrada:
            barras_sobre_umbral[i] = barras_sobre_umbral[i - 1] + 1 if i > 0 else 1
        else:
            barras_sobre_umbral[i] = 0

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            recien_cruzado = barras_sobre_umbral[i] >= 1 and barras_sobre_umbral[i] <= espera_max

            if zi <= -z_entrada and recien_cruzado:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_entrada and recien_cruzado:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if abs(zi) <= z_salida:
                salir = True
            elif abs(zi) >= z_stop:
                salir = True
            elif barras_en_pos >= 1:
                # hold_max: se controla con el propio contador; usamos
                # espera_max como límite de espera en umbral, y un tope
                # independiente de permanencia vía z_stop/z_salida arriba.
                pass

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto