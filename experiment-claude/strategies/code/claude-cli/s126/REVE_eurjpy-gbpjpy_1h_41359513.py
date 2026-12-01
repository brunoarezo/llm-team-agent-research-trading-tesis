import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 300, "int"),
    "pct_vol": (0.1, 0.6, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, pct_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    z = (spread - media) / desv

    ret_spread = spread.diff()
    vol_win = max(5, ventana // 4)
    vol_real = ret_spread.rolling(vol_win).std()

    umbral_vol = vol_real.rolling(500, min_periods=vol_win).quantile(pct_vol)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_realizada"] = vol_real
    out["umbral_vol"] = umbral_vol
    out["filtro_vol_ok"] = vol_real > umbral_vol
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max, pct_vol):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, pct_vol)
    z = ind["z"]
    filtro_vol = ind["filtro_vol_ok"].fillna(False)

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z) & filtro_vol & z_valido
    entradas_corto = (z > umbral_z) & filtro_vol & z_valido

    salidas_por_z = (z.abs() < z_salida) & z_valido

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    n = len(z)
    idx = z.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    largo_vals = entradas_largo.values
    corto_vals = entradas_corto.values
    salida_z_vals = salidas_por_z.values
    sal_largo_vals = np.zeros(n, dtype=bool)
    sal_corto_vals = np.zeros(n, dtype=bool)
    ent_largo_final = np.zeros(n, dtype=bool)
    ent_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        salida_disparada = False

        if en_largo:
            barras_en_pos += 1
            if salida_z_vals[i] or barras_en_pos >= hold_max:
                sal_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0
                salida_disparada = True
        elif en_corto:
            barras_en_pos += 1
            if salida_z_vals[i] or barras_en_pos >= hold_max:
                sal_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0
                salida_disparada = True

        if not en_largo and not en_corto:
            if largo_vals[i] and not corto_vals[i]:
                ent_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif corto_vals[i] and not largo_vals[i]:
                ent_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(ent_largo_final, index=idx)
    entradas_corto_final = pd.Series(ent_corto_final, index=idx)
    salidas_largo = pd.Series(sal_largo_vals, index=idx)
    salidas_corto = pd.Series(sal_corto_vals, index=idx)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto