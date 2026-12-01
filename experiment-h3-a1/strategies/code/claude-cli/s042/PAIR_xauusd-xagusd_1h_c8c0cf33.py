import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "max_bars": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    ma = spread.rolling(window=ventana, min_periods=ventana).mean()
    sd = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - ma) / sd.replace(0.0, np.nan)
    z_abs = z.abs()
    z_abs_prev = z_abs.shift(1)
    contrayendose = z_abs < z_abs_prev

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["ma"] = ma
    out["sd"] = sd
    out["z"] = z
    out["z_abs"] = z_abs
    out["z_abs_prev"] = z_abs_prev
    out["contrayendose"] = contrayendose
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, max_bars):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, max_bars)
    z = ind["z"]
    contrayendose = ind["contrayendose"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    contrae_vals = contrayendose.to_numpy()

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -z_in and contrae_vals[i]:
                entradas_largo_np[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_in and contrae_vals[i]:
                entradas_corto_np[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_out or zi < -z_stop or barras_en_pos >= max_bars:
                salidas_largo_np[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_out or zi > z_stop or barras_en_pos >= max_bars:
                salidas_corto_np[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto