import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ancla": (60, 200, "int"),
    "vol_n": (5, 40, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _ratio(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    # r = log(audusd) - log(1/usdcad) = log(audusd) + log(usdcad)
    r = log_a + log_b
    return r


def indicators(df_a, df_b, ancla, vol_n, z_in, z_out, hold_max):
    r = _ratio(df_a, df_b)

    media = r.rolling(ancla, min_periods=ancla).mean()
    desv = r.rolling(ancla, min_periods=ancla).std()
    z = (r - media) / desv

    # volatilidad realizada del ratio en las ultimas vol_n barras
    ret = r.diff()
    vol_real = ret.rolling(vol_n, min_periods=vol_n).std()
    vol_mediana = vol_real.rolling(ancla, min_periods=ancla).median()
    dispersion_alta = vol_real > vol_mediana

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_real"] = vol_real
    out["vol_mediana"] = vol_mediana
    out["dispersion_alta"] = dispersion_alta
    return out


def generate_signals(df_a, df_b, ancla, vol_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ancla, vol_n, z_in, z_out, hold_max)
    z = ind["z"]
    dispersion_alta = ind["dispersion_alta"].fillna(False)

    validos = z.notna()

    barato = (z < -z_in) & dispersion_alta & validos
    caro = (z > z_in) & dispersion_alta & validos
    cerca_cero = (z.abs() < z_out) & validos

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    idx = z.index
    for i in range(n):
        if not validos.iloc[i]:
            continue

        if posicion == 0:
            if barato.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if cerca_cero.iloc[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cerca_cero.iloc[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto