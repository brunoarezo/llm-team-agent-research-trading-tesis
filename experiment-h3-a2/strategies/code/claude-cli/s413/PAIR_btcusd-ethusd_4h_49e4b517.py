import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (40, 260, "int"),
    "umbral_z": (1.0, 3.2, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (4, 30, "int"),
}


def _ratio_zscore(df_a, df_b, ventana_z):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    ratio = close_b / close_a  # eth/btc
    media = ratio.rolling(ventana_z).mean().shift(1)
    sigma = ratio.rolling(ventana_z).std().shift(1)
    z = (ratio - media) / sigma
    return idx, ratio, media, sigma, z


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    idx, ratio, media, sigma, z = _ratio_zscore(df_a, df_b, ventana_z)
    z_prev = z.shift(1)
    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["media_ratio"] = media
    out["sigma_ratio"] = sigma
    out["z"] = z
    out["z_prev"] = z_prev
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    idx, ratio, media, sigma, z = _ratio_zscore(df_a, df_b, ventana_z)
    z_prev = z.shift(1)

    valido = z.notna() & z_prev.notna()

    # Spread BARATO: eth desplazado a la baja contra btc -> largo spread
    # (comprar B=eth, vender A=btc). La dislocación debe estar abriéndose:
    # z actual más negativo que z anterior.
    entradas_largo = valido & (z < -umbral_z) & (z < z_prev)

    # Spread CARO: eth desplazado al alza contra btc -> corto spread
    entradas_corto = valido & (z > umbral_z) & (z > z_prev)

    # Salidas por convergencia: z vuelve dentro de la banda de salida.
    salida_conv_largo = z.notna() & (z >= -umbral_salida)
    salida_conv_corto = z.notna() & (z <= umbral_salida)

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)
    entradas_largo_final = pd.Series(False, index=z.index)
    entradas_corto_final = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    el_vals = entradas_largo.values
    ec_vals = entradas_corto.values
    sl_vals = salida_conv_largo.values
    sc_vals = salida_conv_corto.values

    el_out = np.zeros(n, dtype=bool)
    ec_out = np.zeros(n, dtype=bool)
    sl_out = np.zeros(n, dtype=bool)
    sc_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(z_vals[i]):
            continue

        if en_largo:
            barras_en_pos += 1
            if sl_vals[i] or barras_en_pos >= hold_max:
                sl_out[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if sc_vals[i] or barras_en_pos >= hold_max:
                sc_out[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if el_vals[i]:
                el_out[i] = True
                en_largo = True
                barras_en_pos = 0
            elif ec_vals[i]:
                ec_out[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(el_out, index=z.index)
    entradas_corto_final = pd.Series(ec_out, index=z.index)
    salidas_largo = pd.Series(sl_out, index=z.index)
    salidas_corto = pd.Series(sc_out, index=z.index)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto