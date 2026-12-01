import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (60, 400, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (20, 300, "int"),
    "vol_min": (0.5, 1.5, "float"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, hold_max, vol_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) + np.log(close_b)

    media = s.rolling(window=z_n, min_periods=z_n).mean()
    std = s.rolling(window=z_n, min_periods=z_n).std()

    z = (s - media) / std

    vol_mediana = std.expanding(min_periods=z_n).median()
    vol_ok = std > (vol_min * vol_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, hold_max, vol_min):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, hold_max, vol_min)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    vol_vals = vol_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vi and zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vi and zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto