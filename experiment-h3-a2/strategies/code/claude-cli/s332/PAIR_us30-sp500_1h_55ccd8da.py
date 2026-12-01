import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "sd_floor": (0.3, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute_z(df_a, df_b, z_window):
    close_a = df_a["close"]
    close_b = df_b["close"]
    s = np.log(close_a) - np.log(close_b)
    m = s.rolling(z_window).mean()
    sd = s.rolling(z_window).std()
    z = (s - m) / sd
    sd_median = sd.rolling(4 * z_window).median()
    return s, m, sd, z, sd_median


def indicators(df_a, df_b, z_window, umbral_z=None, z_entry=None, z_exit=None, sd_floor=None, hold_max=None):
    # umbral_z no es un parametro real de esta estrategia; se mantiene la firma
    # explicita con los nombres reales de PARAM_SPACE.
    s, m, sd, z, sd_median = _compute_z(df_a, df_b, z_window)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = m
    out["desviacion"] = sd
    out["z_score"] = z
    out["sd_mediana_larga"] = sd_median
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, sd_floor, hold_max):
    s, m, sd, z, sd_median = _compute_z(df_a, df_b, z_window)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    sd_vals = sd.to_numpy()
    sd_med_vals = sd_median.to_numpy()

    dispersion_ok = np.zeros(n, dtype=bool)
    valid = ~np.isnan(sd_vals) & ~np.isnan(sd_med_vals)
    dispersion_ok[valid] = sd_vals[valid] >= (sd_floor * sd_med_vals[valid])

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 1:
            bars_in_position += 1
            if abs(zi) <= z_exit or bars_in_position >= hold_max:
                sal_l[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(zi) <= z_exit or bars_in_position >= hold_max:
                sal_c[i] = True
                position = 0
                bars_in_position = 0

        if position == 0:
            if dispersion_ok[i]:
                if zi <= -z_entry:
                    ent_l[i] = True
                    position = 1
                    bars_in_position = 0
                elif zi >= z_entry:
                    ent_c[i] = True
                    position = -1
                    bars_in_position = 0

    entradas_largo = pd.Series(ent_l, index=df_a.index)
    salidas_largo = pd.Series(sal_l, index=df_a.index)
    entradas_corto = pd.Series(ent_c, index=df_a.index)
    salidas_corto = pd.Series(sal_c, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto