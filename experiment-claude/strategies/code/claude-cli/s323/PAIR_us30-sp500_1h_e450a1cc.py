import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 300, "int"),
    "vol_min": (0.3, 1.5, "float"),
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max, vol_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(n_z, min_periods=n_z).mean()
    desv = spread.rolling(n_z, min_periods=n_z).std()

    z = (spread - media) / desv

    # mediana movil de la propia desviación sobre las ultimas 500 barras
    # (solo datos pasados, min_periods evita anclarse a poca muestra)
    desv_mediana = desv.rolling(500, min_periods=n_z).median()
    vol_ok = desv > (vol_min * desv_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max, vol_min):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max, vol_min)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    valid = z.notna() & vol_ok

    entradas_largo = valid & (z < -z_in)
    entradas_corto = valid & (z > z_in)

    # las salidas por reversion no requieren el filtro de volatilidad:
    # una vez dentro, se sale cuando el z vuelve hacia cero
    condicion_salida_z = z.abs() < z_out

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    salida_z_vals = condicion_salida_z.fillna(False).values
    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salida_z_vals[i] or barras_en_pos >= hold_max:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_z_vals[i] or barras_en_pos >= hold_max:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                entradas_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                entradas_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_final, index=idx)
    entradas_corto = pd.Series(entradas_corto_final, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto