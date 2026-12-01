import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (3, 20, "int"),
    "vol_n": (20, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, k, vol_n, umbral_z, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    diff = r_a - r_b
    d = diff.rolling(window=k, min_periods=k).sum()

    std = diff.rolling(window=vol_n, min_periods=vol_n).std()
    z = d / std

    suma_a = r_a.rolling(window=k, min_periods=k).sum()
    suma_b = r_b.rolling(window=k, min_periods=k).sum()

    codireccional = (suma_a > 0) & (suma_b > 0) | (suma_a < 0) & (suma_b < 0)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["std"] = std
    out["z"] = z
    out["suma_a"] = suma_a
    out["suma_b"] = suma_b
    out["codireccional"] = codireccional
    return out


def generate_signals(df_a, df_b, k, vol_n, umbral_z, z_stop, hold_max):
    ind = indicators(df_a, df_b, k, vol_n, umbral_z, z_stop, hold_max)
    z = ind["z"]
    codireccional = ind["codireccional"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & codireccional.notna()

    z_vals = z.values
    codir_vals = codireccional.values
    valido_vals = valido.values

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            if estado != 0:
                # sin datos válidos para evaluar salida por cruce/stop:
                # solo controlamos el hold_max, el resto se decide cuando haya dato
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if estado == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    estado = 0
                    barras_en_pos = 0
            continue

        zi = z_vals[i]
        codir_i = bool(codir_vals[i])

        if estado == 0:
            if zi < -umbral_z and codir_i:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > umbral_z and codir_i:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if zi >= 0 or zi < -z_stop or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi <= 0 or zi > z_stop or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto