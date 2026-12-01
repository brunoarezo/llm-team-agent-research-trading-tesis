import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a + log_b
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sd = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / sd
    z_prev = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["log_eurusd"] = log_a
    out["log_usdchf"] = log_b
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = sd
    out["z"] = z
    out["z_prev"] = z_prev

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & z_prev.notna()

    # primer cruce del umbral de entrada: la barra actual supera el umbral
    # en valor absoluto pero la anterior no lo hacia, evitando reentradas
    # dentro de la misma dislocacion.
    cruce_abajo = valid & (z < -entry_z) & (z_prev >= -entry_z)
    cruce_arriba = valid & (z > entry_z) & (z_prev <= entry_z)

    entradas_largo = cruce_abajo
    entradas_corto = cruce_arriba

    salida_por_z = valid & (z.abs() <= exit_z)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values
    z_prev_vals = z_prev.values
    salida_por_z_vals = salida_por_z.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values

    sal_largo_out = np.zeros(n, dtype=bool)
    sal_corto_out = np.zeros(n, dtype=bool)
    ent_largo_out = np.zeros(n, dtype=bool)
    ent_corto_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid.iloc[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            if salida_por_z_vals[i] or barras_en_pos >= hold_max:
                sal_largo_out[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salida_por_z_vals[i] or barras_en_pos >= hold_max:
                sal_corto_out[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_vals[i]:
                ent_largo_out[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                ent_corto_out[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo_final = pd.Series(ent_largo_out, index=idx)
    salidas_largo_final = pd.Series(sal_largo_out, index=idx)
    entradas_corto_final = pd.Series(ent_corto_out, index=idx)
    salidas_corto_final = pd.Series(sal_corto_out, index=idx)

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )