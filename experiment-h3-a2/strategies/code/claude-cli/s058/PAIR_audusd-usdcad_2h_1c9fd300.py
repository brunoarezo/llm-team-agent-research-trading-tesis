import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "max_barras": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_stop, max_barras):
    # df_a = audusd, df_b = usdcad
    log_a = np.log(df_a["close"])
    log_c_inv = np.log(1.0 / df_b["close"])

    media_a = log_a.rolling(window=ventana, min_periods=ventana).mean()
    std_a = log_a.rolling(window=ventana, min_periods=ventana).std()
    z_a = (log_a - media_a) / std_a

    media_c = log_c_inv.rolling(window=ventana, min_periods=ventana).mean()
    std_c = log_c_inv.rolling(window=ventana, min_periods=ventana).std()
    z_c = (log_c_inv - media_c) / std_c

    spread = z_a - z_c

    out = pd.DataFrame(index=df_a.index)
    out["log_audusd"] = log_a
    out["log_inv_usdcad"] = log_c_inv
    out["z_audusd"] = z_a
    out["z_usdcad_inv"] = z_c
    out["spread"] = spread
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_stop, max_barras):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_stop, max_barras)
    d = ind["spread"]
    n = len(d)

    entradas_largo = pd.Series(False, index=d.index)
    salidas_largo = pd.Series(False, index=d.index)
    entradas_corto = pd.Series(False, index=d.index)
    salidas_corto = pd.Series(False, index=d.index)

    d_vals = d.to_numpy()
    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        val = d_vals[i]
        if np.isnan(val):
            continue

        if posicion == 0:
            if val < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif val > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if val >= 0.0 or val < -z_stop or barras_en_pos >= max_barras:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if val <= 0.0 or val > z_stop or barras_en_pos >= max_barras:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto