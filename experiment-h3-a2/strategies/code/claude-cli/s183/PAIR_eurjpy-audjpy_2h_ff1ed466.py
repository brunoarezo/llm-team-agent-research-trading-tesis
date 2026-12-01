import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 400, "int"),
    "z_entrada": (0.5, 3.5, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (5, 150, "int"),
    "vol_min": (0.0, 2.0, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_min):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / sigma
    sigma_ref = sigma.expanding(min_periods=ventana).median()
    vol_ok = sigma >= (vol_min * sigma_ref)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_ref"] = sigma_ref
    out["vol_ok"] = vol_ok.fillna(False)
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_min):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_min)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].values
    vol_vals = ind["vol_ok"].values

    position = 0
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = bool(vol_vals[i])
        valid = np.isfinite(zi)

        if position == 0:
            if valid and vi and zi <= -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and vi and zi >= z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = False
            if valid and abs(zi) <= z_salida:
                do_exit = True
            elif bars_in_pos >= hold_max:
                do_exit = True

            if do_exit:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto