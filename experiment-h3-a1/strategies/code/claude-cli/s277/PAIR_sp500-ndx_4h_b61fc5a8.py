import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla_n": (30, 150, "int"),
    "vol_n": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "min_move": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ancla_n, vol_n, z_in, min_move, hold_max):
    ratio = df_a["close"] / df_b["close"]

    media = ratio.rolling(ancla_n, min_periods=ancla_n).mean()
    stdev = ratio.rolling(ancla_n, min_periods=ancla_n).std()

    desvio = (ratio - media) / stdev

    delta_ratio = ratio.diff()
    vol_delta = delta_ratio.rolling(vol_n, min_periods=vol_n).std()

    dislocacion_abs = (ratio - media).abs()
    umbral_dislocacion = min_move * vol_delta

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["stdev"] = stdev
    out["desvio"] = desvio
    out["vol_delta"] = vol_delta
    out["dislocacion_abs"] = dislocacion_abs
    out["umbral_dislocacion"] = umbral_dislocacion
    return out


def generate_signals(df_a, df_b, ancla_n, vol_n, z_in, min_move, hold_max):
    ind = indicators(df_a, df_b, ancla_n, vol_n, z_in, min_move, hold_max)

    desvio = ind["desvio"]
    dislocacion_suficiente = ind["dislocacion_abs"] > ind["umbral_dislocacion"]
    valido = desvio.notna() & ind["vol_delta"].notna()

    cond_barato = (desvio < -z_in) & dislocacion_suficiente & valido
    cond_caro = (desvio > z_in) & dislocacion_suficiente & valido

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    desvio_vals = desvio.values
    barato_vals = cond_barato.values
    caro_vals = cond_caro.values
    valido_vals = valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if barato_vals[i]:
                posicion = 1
                barras_en_pos = 0
                el[i] = True
            elif caro_vals[i]:
                posicion = -1
                barras_en_pos = 0
                ec[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if desvio_vals[i] >= 0 or barras_en_pos >= hold_max:
                posicion = 0
                sl[i] = True
        elif posicion == -1:
            barras_en_pos += 1
            if desvio_vals[i] <= 0 or barras_en_pos >= hold_max:
                posicion = 0
                sc[i] = True

    entradas_largo = pd.Series(el, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto