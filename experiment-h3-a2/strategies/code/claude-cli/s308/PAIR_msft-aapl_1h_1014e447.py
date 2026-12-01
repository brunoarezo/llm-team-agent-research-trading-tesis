import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "k_stop": (3.0, 6.0, "float"),
    "hold_max": (5, 80, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    mu = s.rolling(ventana).mean().shift(1)
    sd = s.rolling(ventana).std().shift(1)
    sd_median = sd.rolling(ventana).median().shift(1)
    return s, mu, sd, sd_median


def indicators(df_a, df_b, ventana, k_banda, k_stop, hold_max):
    s, mu, sd, sd_median = _spread_stats(df_a, df_b, ventana)
    dist = s - mu
    z = dist / sd

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = mu
    out["desviacion"] = sd
    out["desviacion_mediana"] = sd_median
    out["distancia"] = dist
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, k_banda, k_stop, hold_max):
    s, mu, sd, sd_median = _spread_stats(df_a, df_b, ventana)
    dist = s - mu

    valid = sd.notna() & mu.notna() & sd_median.notna() & (sd > sd_median)

    barato = valid & (dist <= -k_banda * sd)
    caro = valid & (dist >= k_banda * sd)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    dist_vals = dist.values
    sd_vals = sd.values
    barato_vals = barato.values
    caro_vals = caro.values
    valid_vals = valid.values

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        d = dist_vals[i]
        v = valid_vals[i]
        sdv = sd_vals[i]

        if posicion == 0:
            if v and barato_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif v and caro_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if posicion == 1:
                if not np.isnan(d) and d >= 0:
                    salir = True
                elif v and not np.isnan(sdv) and d <= -k_stop * sdv:
                    salir = True
                elif barras_en_pos >= hold_max:
                    salir = True
                if salir:
                    sl[i] = True
                    posicion = 0
                    barras_en_pos = 0
            else:
                if not np.isnan(d) and d <= 0:
                    salir = True
                elif v and not np.isnan(sdv) and d >= k_stop * sdv:
                    salir = True
                elif barras_en_pos >= hold_max:
                    salir = True
                if salir:
                    sc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto