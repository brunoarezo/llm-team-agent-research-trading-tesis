import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    std = spread.rolling(ventana).std()
    z = (spread - media) / std

    std_pct20 = std.rolling(ventana).apply(
        lambda x: np.nanpercentile(x, 20), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_pct20"] = std_pct20
    out["std_valido"] = std > std_pct20
    return out


def generate_signals(df_a, df_b, ventana, umbral_z):
    ind = indicators(df_a, df_b, ventana, umbral_z)
    z = ind["z"]
    std_valido = ind["std_valido"].fillna(False)

    umbral_salida = 0.3
    umbral_ruptura = 4.0
    barras_max = 72

    z_valid = z.notna()

    entradas_largo = (z < -umbral_z) & std_valido & z_valid
    entradas_corto = (z > umbral_z) & std_valido & z_valid

    convergencia = (z.abs() < umbral_salida) & z_valid
    ruptura = (z.abs() > umbral_ruptura) & z_valid

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values
    convergencia_arr = convergencia.values
    ruptura_arr = ruptura.values

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if convergencia_arr[i] or ruptura_arr[i] or barras_en_pos >= barras_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if convergencia_arr[i] or ruptura_arr[i] or barras_en_pos >= barras_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if entradas_largo_arr[i]:
                entradas_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                entradas_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_out = pd.Series(entradas_largo_final, index=idx)
    entradas_corto_out = pd.Series(entradas_corto_final, index=idx)
    salidas_largo_out = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto_out = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out