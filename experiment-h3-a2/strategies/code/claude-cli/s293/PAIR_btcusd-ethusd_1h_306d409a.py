import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "max_vol_spread": (1.2, 3.0, "float"),
    "hold_max": (24, 240, "int"),
}


def _log_ratio(df_a, df_b):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    log_ratio = np.log(close_a.loc[idx] / close_b.loc[idx])
    return log_ratio.reindex(idx)


def indicators(df_a, df_b, n_media, z_entrada, z_salida, max_vol_spread, hold_max):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=n_media, min_periods=n_media).mean()
    desv = log_ratio.rolling(window=n_media, min_periods=n_media).std()
    z = (log_ratio - media) / desv

    barras_anio = 24 * 365
    mediana_vol_anual = desv.rolling(window=barras_anio, min_periods=n_media).median()
    vol_ratio = desv / mediana_vol_anual

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_vol_anual"] = mediana_vol_anual
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df_a, df_b, n_media, z_entrada, z_salida, max_vol_spread, hold_max):
    ind = indicators(df_a, df_b, n_media, z_entrada, z_salida, max_vol_spread, hold_max)

    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    idx = z.index

    vol_ok = (vol_ratio < max_vol_spread) & vol_ratio.notna()
    z_valid = z.notna()

    cond_base = vol_ok & z_valid

    entradas_largo = cond_base & (z < -z_entrada)
    entradas_corto = cond_base & (z > z_entrada)

    # Aseguramos exclusividad estricta (por construcción ya lo son, pero por seguridad)
    entradas_largo = entradas_largo & ~entradas_corto

    salida_por_z = z_valid & (z.abs() < z_salida)

    n = len(idx)
    en_largo = False
    en_corto = False
    barras_en_pos = 0

    salidas_largo_vals = [False] * n
    salidas_corto_vals = [False] * n
    entradas_largo_vals = [False] * n
    entradas_corto_vals = [False] * n

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_por_z_arr = salida_por_z.to_numpy()

    for i in range(n):
        salir_largo = False
        salir_corto = False

        if en_largo:
            barras_en_pos += 1
            if salida_por_z_arr[i] or barras_en_pos >= hold_max:
                salir_largo = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_por_z_arr[i] or barras_en_pos >= hold_max:
                salir_corto = True
                en_corto = False
                barras_en_pos = 0

        entrar_largo = False
        entrar_corto = False

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                entrar_largo = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                entrar_corto = True
                en_corto = True
                barras_en_pos = 0

        entradas_largo_vals[i] = entrar_largo
        entradas_corto_vals[i] = entrar_corto
        salidas_largo_vals[i] = salir_largo
        salidas_corto_vals[i] = salir_corto

    entradas_largo_final = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo_final = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto_final = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto_final = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final