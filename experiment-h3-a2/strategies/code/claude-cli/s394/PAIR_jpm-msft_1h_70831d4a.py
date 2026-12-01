import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_anclaje": (20, 150, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 30, "int"),
    "mult_rango": (0.8, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, ventana_anclaje, z_entrada, z_salida, hold_max, mult_rango):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    r = log_a - log_b

    m = r.rolling(window=ventana_anclaje, min_periods=ventana_anclaje).mean()
    s = r.rolling(window=ventana_anclaje, min_periods=ventana_anclaje).std()
    z = (r - m) / s.replace(0.0, np.nan)

    tr_a = _true_range(a)
    med_tr_a = tr_a.rolling(window=50, min_periods=50).median()
    rango_rel_a = tr_a / med_tr_a.replace(0.0, np.nan)

    tr_b = _true_range(b)
    med_tr_b = tr_b.rolling(window=50, min_periods=50).median()
    rango_rel_b = tr_b / med_tr_b.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["m"] = m
    out["s"] = s
    out["z"] = z
    out["rango_rel_a"] = rango_rel_a
    out["rango_rel_b"] = rango_rel_b

    return out


def generate_signals(df_a, df_b, ventana_anclaje, z_entrada, z_salida, hold_max, mult_rango):
    ind = indicators(df_a, df_b, ventana_anclaje, z_entrada, z_salida, hold_max, mult_rango)
    idx = ind.index

    z = ind["z"]
    rango_rel_a = ind["rango_rel_a"]
    rango_rel_b = ind["rango_rel_b"]

    valid = z.notna() & rango_rel_a.notna() & rango_rel_b.notna()

    # Spread barato: comprar A (jpm), vender B (msft) -> entrada en largo del spread
    entradas_largo_raw = valid & (z <= -z_entrada) & (rango_rel_a <= mult_rango)
    # Spread caro: vender A (jpm), comprar B (msft) -> entrada en corto del spread
    entradas_corto_raw = valid & (z >= z_entrada) & (rango_rel_a <= mult_rango)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    entradas_largo_vals = entradas_largo_raw.values
    entradas_corto_vals = entradas_corto_raw.values

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not math.isnan(zi) if zi is not None else False

        if position == 0:
            if entradas_largo_vals[i] and not entradas_corto_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i] and not entradas_largo_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                barras_en_pos = 0
        elif position == 1:
            barras_en_pos += 1
            salir_anclaje = zi_valid and (abs(zi) <= z_salida)
            salir_tiempo = barras_en_pos >= hold_max
            if salir_anclaje or salir_tiempo:
                salidas_largo.iloc[i] = True
                position = 0
                barras_en_pos = 0
        elif position == -1:
            barras_en_pos += 1
            salir_anclaje = zi_valid and (abs(zi) <= z_salida)
            salir_tiempo = barras_en_pos >= hold_max
            if salir_anclaje or salir_tiempo:
                salidas_corto.iloc[i] = True
                position = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto