import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 130, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (10, 80, "int"),
    "drift_cap": (0.2, 2.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, hold_max, drift_cap):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    sma_short = spread.rolling(ventana, min_periods=ventana).mean()
    std_short = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    sma_long = spread.rolling(3 * ventana, min_periods=3 * ventana).mean()

    z = (spread - sma_short) / std_short.replace(0, np.nan)
    drift = (sma_short - sma_long).abs()
    drift_ok = drift < (drift_cap * std_short)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["sma_short"] = sma_short
    out["std_short"] = std_short
    out["sma_long"] = sma_long
    out["z"] = z
    out["drift"] = drift
    out["drift_ok"] = drift_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, drift_cap):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max, drift_cap)
    z = ind["z"]
    drift_ok = ind["drift_ok"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    drift_vals = drift_ok.to_numpy()

    z_prev = np.roll(z_vals, 1)
    z_prev[0] = np.nan

    valid = ~np.isnan(z_vals) & ~np.isnan(z_prev)

    cruza_abajo_entry = valid & (z_prev >= -umbral_z) & (z_vals < -umbral_z)
    cruza_arriba_entry = valid & (z_prev <= umbral_z) & (z_vals > umbral_z)

    cruza_cero_desde_abajo = valid & (z_prev < 0) & (z_vals >= 0)
    cruza_cero_desde_arriba = valid & (z_prev > 0) & (z_vals <= 0)
    cierre_por_cruce = cruza_cero_desde_abajo | cruza_cero_desde_arriba

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        salir = False
        if en_largo or en_corto:
            barras_en_pos += 1
            if cierre_por_cruce[i] or barras_en_pos >= hold_max:
                salir = True

        if salir:
            if en_largo:
                sal_l[i] = True
            elif en_corto:
                sal_c[i] = True
            en_largo = False
            en_corto = False
            barras_en_pos = 0

        if not en_largo and not en_corto:
            if drift_vals[i] and cruza_abajo_entry[i]:
                ent_l[i] = True
                en_largo = True
                barras_en_pos = 0
            elif drift_vals[i] and cruza_arriba_entry[i]:
                ent_c[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto