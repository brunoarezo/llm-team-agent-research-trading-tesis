import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, vol_max, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(z_n, min_periods=z_n).mean()
    desv = spread.rolling(z_n, min_periods=z_n).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    ret_spread = spread.diff()
    vol_actual = ret_spread.rolling(z_n, min_periods=z_n).std(ddof=0)
    vol_mediana = vol_actual.rolling(500, min_periods=z_n).median()
    vol_ratio = vol_actual / vol_mediana.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_actual"] = vol_actual
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, vol_max, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, vol_max, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = z.notna() & vol_ratio.notna()
    regimen_ok = vol_ratio <= vol_max

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    valido_vals = valido.to_numpy()
    regimen_vals = regimen_ok.to_numpy()

    for i in range(n):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]

        if posicion == 0:
            if regimen_vals[i] and zi <= -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif regimen_vals[i] and zi >= z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto