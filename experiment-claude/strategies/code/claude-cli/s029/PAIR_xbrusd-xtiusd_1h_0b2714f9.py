import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_bars": (5, 100, "int"),
    "min_vol": (0.0001, 0.01, "float"),
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_bars, min_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=n_z, min_periods=n_z).mean()
    desv = spread.rolling(window=n_z, min_periods=n_z).std()

    z = (spread - media) / desv

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_bars, min_vol):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_bars, min_vol)
    z = ind["z"]
    desv = ind["desv"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    desv_vals = desv.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = desv_vals[i]

        if np.isnan(zi) or np.isnan(di):
            continue

        vol_ok = di > min_vol

        if estado == 0:
            if vol_ok and zi < -z_in:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif vol_ok and zi > z_in:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_bars:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_bars:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto