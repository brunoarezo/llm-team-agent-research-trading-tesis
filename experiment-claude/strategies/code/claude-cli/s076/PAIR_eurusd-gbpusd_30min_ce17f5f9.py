import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_hold": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv

    desv_mediana = desv.rolling(window=200, min_periods=200).median()
    filtro_vol = desv > desv_mediana

    out = pd.DataFrame(index=r.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["filtro_vol"] = filtro_vol
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    filtro_vals = filtro_vol.values

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if fi and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif fi and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zi) < exit_z or barras_en_pos >= max_hold:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zi) < exit_z or barras_en_pos >= max_hold:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto