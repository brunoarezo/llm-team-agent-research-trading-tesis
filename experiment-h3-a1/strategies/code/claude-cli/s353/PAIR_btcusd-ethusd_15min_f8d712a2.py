import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_evt": (4, 40, "int"),
    "n_vol": (20, 200, "int"),
    "k_in": (1.0, 4.0, "float"),
    "k_out": (0.2, 2.0, "float"),
    "hold_max": (4, 96, "int"),
}


def _event_diff(df_a, df_b, n_evt):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r_a = log_a - log_a.shift(n_evt)
    r_b = log_b - log_b.shift(n_evt)
    g = r_a - r_b
    return g


def indicators(df_a, df_b, n_evt, n_vol, k_in, k_out, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    g = _event_diff(df_a, df_b, n_evt)

    # Escala del diferencial: desviación típica de g sobre n_vol barras,
    # desplazada una barra para no usar información de la barra actual.
    sigma_g = g.rolling(n_vol).std().shift(1)

    # Filtro de régimen: volatilidad agregada reciente de btc (df_a) elevada
    # respecto a su propia mediana móvil -> solo operar bajo estrés.
    r_a_1 = np.log(df_a["close"]) - np.log(df_a["close"].shift(1))
    vol_a = r_a_1.rolling(n_vol).std().shift(1)
    vol_a_med = vol_a.rolling(n_vol).median().shift(1)

    z = g / sigma_g

    out = pd.DataFrame(index=idx)
    out["g"] = g
    out["sigma_g"] = sigma_g
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_a_med"] = vol_a_med
    out["regimen_activo"] = vol_a > vol_a_med
    out["umbral_in_sup"] = k_in
    out["umbral_in_inf"] = -k_in
    out["umbral_out"] = k_out
    return out


def generate_signals(df_a, df_b, n_evt, n_vol, k_in, k_out, hold_max):
    ind = indicators(df_a, df_b, n_evt, n_vol, k_in, k_out, hold_max)
    idx = ind.index

    z = ind["z"]
    regimen = ind["regimen_activo"].fillna(False)
    valid = z.notna() & regimen

    # Entrada largo spread (comprar A=btc, vender B=eth): diferencial MUY
    # negativo (btc cayó mucho más que eth) bajo régimen de estrés.
    entradas_largo = valid & (z < -k_in)
    # Entrada corto spread: diferencial MUY positivo.
    entradas_corto = valid & (z > k_in)

    # Resolver exclusividad simultánea (no debería poder darse por los
    # umbrales opuestos, pero se fuerza por seguridad).
    ambos = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~ambos
    entradas_corto = entradas_corto & ~ambos

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    out_largo = np.zeros(len(idx), dtype=bool)
    out_corto = np.zeros(len(idx), dtype=bool)
    in_largo = np.zeros(len(idx), dtype=bool)
    in_corto = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]

        if en_largo:
            barras_en_pos += 1
            reabsorbido = (not np.isnan(zi)) and (abs(zi) < k_out)
            if reabsorbido or barras_en_pos >= hold_max:
                out_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            reabsorbido = (not np.isnan(zi)) and (abs(zi) < k_out)
            if reabsorbido or barras_en_pos >= hold_max:
                out_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                in_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                in_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(in_largo, index=idx)
    entradas_corto_final = pd.Series(in_corto, index=idx)
    salidas_largo = pd.Series(out_largo, index=idx)
    salidas_corto = pd.Series(out_corto, index=idx)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto