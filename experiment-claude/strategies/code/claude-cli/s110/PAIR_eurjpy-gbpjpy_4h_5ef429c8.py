import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (30, 150, "int"),
    "entrada_z": (1.3, 3.2, "float"),
    "salida_z": (0.2, 1.2, "float"),
    "amplitud_min": (0.0012, 0.0060, "float"),
    "hold_max": (15, 90, "int"),
}


def _residual(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    r = r.loc[df_a.index.intersection(df_b.index)]
    return r


def indicators(df_a, df_b, ventana_z, entrada_z, salida_z, amplitud_min, hold_max):
    idx = df_a.index.intersection(df_b.index)
    log_a = np.log(df_a.loc[idx, "close"])
    log_b = np.log(df_b.loc[idx, "close"])
    r = log_a - log_b

    media = r.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = r.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    z = (r - media) / desv.replace(0.0, np.nan)

    amplitud_ok = desv >= amplitud_min

    out = pd.DataFrame(
        {
            "residuo": r,
            "media_residuo": media,
            "desv_residuo": desv,
            "z": z,
            "amplitud_ok": amplitud_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana_z, entrada_z, salida_z, amplitud_min, hold_max):
    ind = indicators(df_a, df_b, ventana_z, entrada_z, salida_z, amplitud_min, hold_max)
    idx = ind.index

    z = ind["z"]
    amplitud_ok = ind["amplitud_ok"].fillna(False)

    valid = z.notna()

    entradas_largo = (z < -entrada_z) & amplitud_ok & valid
    entradas_corto = (z > entrada_z) & amplitud_ok & valid

    # Aseguramos exclusividad explícita (por construcción ya lo son,
    # z no puede ser simultáneamente < -entrada_z y > entrada_z).
    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    salidas_z = z.abs() <= salida_z

    # Salidas por tiempo máximo en posición, calculadas de forma vectorizada
    # llevando la cuenta de barras transcurridas desde la última entrada,
    # sin usar información futura (solo estado acumulado hacia adelante).
    n = len(idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_z_arr = salidas_z.to_numpy()
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if bool(salidas_z_arr[i]) or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if bool(salidas_z_arr[i]) or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if bool(entradas_largo_arr[i]):
                en_largo = True
                barras_en_pos = 0
            elif bool(entradas_corto_arr[i]):
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto