import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "min_disp": (0.3, 0.9, "float"),
    "hold_max": (10, 150, "int"),
}


def _spread_stats(df_a, df_b, ventana_z):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = (log_a - log_b).copy()
    s.name = "spread"

    media = s.rolling(window=ventana_z, min_periods=ventana_z).mean()
    stdev = s.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    ventana_larga = ventana_z * 4
    stdev_larga = s.rolling(window=ventana_larga, min_periods=ventana_larga).std(ddof=0)

    z = (s - media) / stdev.replace(0.0, np.nan)

    return s, media, stdev, stdev_larga, z


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, min_disp, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    s, media, stdev, stdev_larga, z = _spread_stats(df_a, df_b, ventana_z)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media_spread"] = media
    out["stdev_spread"] = stdev
    out["stdev_spread_larga"] = stdev_larga
    out["z"] = z
    out["dispersion_ok"] = stdev > (min_disp * stdev_larga)

    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, min_disp, hold_max):
    idx = df_a.index.intersection(df_b.index)

    s, media, stdev, stdev_larga, z = _spread_stats(df_a.loc[idx], df_b.loc[idx], ventana_z)

    dispersion_ok = (stdev > (min_disp * stdev_larga)).fillna(False)
    z_valid = z.notna()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cond_base = z_valid & dispersion_ok

    entrada_largo_mask = cond_base & (z < -z_entrada)
    entrada_corto_mask = cond_base & (z > z_entrada)
    salida_mask = z_valid & (z.abs() < z_salida)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    entrada_largo_vals = entrada_largo_mask.to_numpy()
    entrada_corto_vals = entrada_corto_mask.to_numpy()
    salida_vals = salida_mask.to_numpy()
    z_valid_vals = z_valid.to_numpy()

    out_entradas_largo = np.zeros(len(idx), dtype=bool)
    out_salidas_largo = np.zeros(len(idx), dtype=bool)
    out_entradas_corto = np.zeros(len(idx), dtype=bool)
    out_salidas_corto = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not z_valid_vals[i]:
            if position != 0:
                barras_en_pos += 1
            continue

        if position == 0:
            if entrada_largo_vals[i]:
                out_entradas_largo[i] = True
                position = 1
                barras_en_pos = 0
            elif entrada_corto_vals[i]:
                out_entradas_corto[i] = True
                position = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            debe_salir = salida_vals[i] or (barras_en_pos >= hold_max)
            if debe_salir:
                if position == 1:
                    out_salidas_largo[i] = True
                else:
                    out_salidas_corto[i] = True
                position = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto