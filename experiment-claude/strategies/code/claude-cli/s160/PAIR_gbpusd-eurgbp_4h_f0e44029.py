import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "k_barras": (2, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, k_barras, hold_max):
    """
    df_a = gbpusd, df_b = eurgbp.
    r = log(gbpusd) + log(eurgbp) = log(eurusd implícito por la pata libra).
    Todo se calcula con ventanas rolling causales (solo pasado + barra actual).
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) + np.log(close_b)

    media = r.rolling(lookback).mean()
    desvio = r.rolling(lookback).std()
    z = (r - media) / desvio

    # Magnitud del movimiento reciente del spread (causal: diff hacia atrás)
    delta_r = r.diff(k_barras).abs()
    delta_mediana = delta_r.rolling(lookback).median()
    dislocacion = delta_r > delta_mediana

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["delta_r"] = delta_r
    out["delta_mediana"] = delta_mediana
    out["dislocacion"] = dislocacion
    # z_exit y hold_max no transforman el indicador continuo, solo rigen
    # cuándo se cierra la posición (ver generate_signals), pero se dejan
    # declarados aquí para respetar el contrato de firma homogénea.
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, k_barras, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, k_barras, hold_max)
    z = ind["z"]
    dislocacion = ind["dislocacion"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    dis_vals = dislocacion.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = bool(dis_vals[i])
        valido = not np.isnan(zi)
        salio_esta_barra = False

        if en_largo:
            barras_en_pos += 1
            if valido and (abs(zi) <= z_exit or barras_en_pos >= hold_max):
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
                salio_esta_barra = True
        elif en_corto:
            barras_en_pos += 1
            if valido and (abs(zi) <= z_exit or barras_en_pos >= hold_max):
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
                salio_esta_barra = True

        # No se abre posición nueva en la misma barra en que se cerró otra,
        # y nunca se abren largo y corto a la vez (exclusividad garantizada).
        if not en_largo and not en_corto and valido and not salio_esta_barra:
            if di and zi < -z_entry:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif di and zi > z_entry:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto