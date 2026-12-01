import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vent": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 0.8, "float"),
    "hold_max": (4, 30, "int"),
    "vol_max_mult": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, n_vent, z_entrada, z_salida, hold_max, vol_max_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=n_vent, min_periods=n_vent).mean()
    sd = ratio.rolling(window=n_vent, min_periods=n_vent).std()
    z = (ratio - media) / sd

    ret_ratio = ratio.diff()
    vol_actual = ret_ratio.rolling(window=n_vent, min_periods=n_vent).std()
    vol_mediana_250 = vol_actual.rolling(window=250, min_periods=max(n_vent, 30)).median()
    vol_ok = vol_actual < (vol_max_mult * vol_mediana_250)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["media"] = media
    out["sd"] = sd
    out["z"] = z
    out["vol_actual"] = vol_actual
    out["vol_mediana_250"] = vol_mediana_250
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, n_vent, z_entrada, z_salida, hold_max, vol_max_mult):
    ind = indicators(df_a, df_b, n_vent, z_entrada, z_salida, hold_max, vol_max_mult)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(ind)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    z_vals = z.values
    vol_ok_vals = vol_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        voli = vol_ok_vals[i]
        valido = not math.isnan(zi) if zi is not None else False
        if isinstance(zi, float) and math.isnan(zi):
            valido = False
        else:
            valido = True

        if posicion == 0:
            if valido and voli and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and voli and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir_reversion = valido and (abs(zi) < z_salida)
            salir_tiempo = barras_en_pos >= hold_max
            if salir_reversion or salir_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir_reversion = valido and (abs(zi) < z_salida)
            salir_tiempo = barras_en_pos >= hold_max
            if salir_reversion or salir_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto