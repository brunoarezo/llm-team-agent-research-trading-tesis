import numpy as np
import pandas as pd

PARAM_SPACE = {
    "d_win": (4, 24, "int"),
    "norm_win": (30, 150, "int"),
    "k_in": (1.2, 3.5, "float"),
    "hold_max": (4, 40, "int"),
}

HORA_INI = 0
HORA_FIN = 6
K_OUT = 0.5


def _robust_sigma(x, norm_win):
    med = x.rolling(norm_win, min_periods=norm_win).median()
    mad = (x - med).abs().rolling(norm_win, min_periods=norm_win).median()
    sigma = mad * 1.4826
    sigma = sigma.replace(0.0, np.nan)
    return sigma


def indicators(df_a, df_b, d_win, norm_win, k_in, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_b = log_a - log_a.shift(d_win)
    r_t = log_b - log_b.shift(d_win)

    d = r_b - r_t

    sigma_d = _robust_sigma(d, norm_win)

    k = d / sigma_d

    hour = pd.Series(d.index, index=d.index).apply(lambda ts: ts.hour)
    if HORA_INI <= HORA_FIN:
        en_ventana = (hour >= HORA_INI) & (hour < HORA_FIN)
    else:
        en_ventana = (hour >= HORA_INI) | (hour < HORA_FIN)

    out = pd.DataFrame(index=d.index)
    out["r_b"] = r_b
    out["r_t"] = r_t
    out["d"] = d
    out["sigma_d"] = sigma_d
    out["k"] = k
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df_a, df_b, d_win, norm_win, k_in, hold_max):
    ind = indicators(df_a, df_b, d_win, norm_win, k_in, hold_max)
    k = ind["k"]
    en_ventana = ind["en_ventana"]

    idx = k.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    hour = pd.Series(idx, index=idx).apply(lambda ts: ts.hour)
    # Primera barra de la sesión de Londres: transición de fuera-de-Londres a
    # hora de Londres (aprox. 7 UTC), usada como corte forzado de salida.
    LONDON_START = 7
    es_inicio_londres = (hour == LONDON_START) & (hour.shift(1) != LONDON_START)
    es_inicio_londres = es_inicio_londres.fillna(False)

    valid = k.notna()

    posicion = 0  # 1 = largo spread, -1 = corto spread, 0 = plano
    barras_en_pos = 0

    k_vals = k.values
    en_ventana_vals = en_ventana.values
    valid_vals = valid.values
    londres_vals = es_inicio_londres.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        kv = k_vals[i]

        if posicion == 0:
            if en_ventana_vals[i]:
                if kv < -k_in:
                    posicion = 1
                    barras_en_pos = 0
                    el[i] = True
                elif kv > k_in:
                    posicion = -1
                    barras_en_pos = 0
                    ec[i] = True
        else:
            barras_en_pos += 1
            salir = (abs(kv) < K_OUT) or (barras_en_pos >= hold_max) or londres_vals[i]
            if salir:
                if posicion == 1:
                    sl[i] = True
                else:
                    sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto