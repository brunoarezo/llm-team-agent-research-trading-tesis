import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lb": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _compute_z(df_a, df_b, n_lb):
    close_a = df_a["close"]
    close_b = df_b["close"]
    ret_rel = np.log(close_a) - np.log(close_b)
    media = ret_rel.rolling(window=n_lb, min_periods=n_lb).mean()
    sigma = ret_rel.rolling(window=n_lb, min_periods=n_lb).std()
    z = (ret_rel - media) / sigma.replace(0, np.nan)
    return ret_rel, media, sigma, z


def indicators(df_a, df_b, n_lb, z_entry, z_exit, z_stop, hold_max):
    ret_rel, media, sigma, z = _compute_z(df_a, df_b, n_lb)
    out = pd.DataFrame(index=df_a.index)
    out["ret_rel"] = ret_rel
    out["media_rel"] = media
    out["sigma_rel"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_lb, z_entry, z_exit, z_stop, hold_max):
    _, _, _, z = _compute_z(df_a, df_b, n_lb)
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if abs(zi) < z_exit:
                salir = True
            elif abs(zi) > z_stop:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto