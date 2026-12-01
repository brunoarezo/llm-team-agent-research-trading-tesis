import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_k": (1.0, 3.0, "float"),
    "max_hold": (10, 200, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, vol_k, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(window=z_n, min_periods=z_n).mean()
    desv = r.rolling(window=z_n, min_periods=z_n).std()

    z = (r - media) / desv

    ret_r = r.diff()
    vol_n = z_n
    vol_reciente = ret_r.rolling(window=vol_n, min_periods=vol_n).std()
    vol_base = vol_reciente.rolling(window=4 * vol_n, min_periods=4 * vol_n).mean()
    regimen_ok = vol_reciente < (vol_k * vol_base)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_reciente"] = vol_reciente
    out["vol_base"] = vol_base
    out["regimen_ok"] = regimen_ok

    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, vol_k, max_hold):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, vol_k, max_hold)

    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    z_valid = z.notna()

    barato = (z < -z_entry) & regimen_ok & z_valid
    caro = (z > z_entry) & regimen_ok & z_valid
    vuelta_norma = (z.abs() < z_exit) & z_valid

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    idx = z.index
    for i in range(n):
        if posicion == 0:
            if barato.iloc[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif caro.iloc[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True
        else:
            barras_en_pos += 1
            salir_por_reversion = bool(vuelta_norma.iloc[i])
            salir_por_tiempo = barras_en_pos >= max_hold

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto