import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 80, "int"),
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 100, "int"),
}


def indicators(df_a, df_b, n_vol, n_z, z_entrada, z_salida, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_e = np.log(close_a) - np.log(close_a.shift(1))
    r_g = np.log(close_b) - np.log(close_b.shift(1))

    vol_e = r_e.rolling(n_vol).std().shift(1)
    vol_g = r_g.rolling(n_vol).std().shift(1)

    d = (r_e / vol_e) - (r_g / vol_g)
    d = d.replace([np.inf, -np.inf], np.nan)

    S = d.rolling(n_z).sum()
    media_S = S.rolling(n_z).mean()
    desv_S = S.rolling(n_z).std()

    z = (S - media_S) / desv_S
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_e"] = r_e
    out["r_g"] = r_g
    out["vol_e"] = vol_e
    out["vol_g"] = vol_g
    out["d"] = d
    out["S"] = S
    out["media_S"] = media_S
    out["desv_S"] = desv_S
    out["z"] = z

    return out


def generate_signals(df_a, df_b, n_vol, n_z, z_entrada, z_salida, max_barras):
    ind = indicators(df_a, df_b, n_vol, n_z, z_entrada, z_salida, max_barras)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zi) < z_salida or barras_en_pos >= max_barras:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zi) < z_salida or barras_en_pos >= max_barras:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto