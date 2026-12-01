import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (250, 600, "int"),
    "umbral_z": (1.75, 2.75, "float"),
    "umbral_salida": (0.0, 0.6, "float"),
    "hold_max": (60, 150, "int"),
}


def indicators(df_a, df_b, n_z, umbral_z, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(n_z, min_periods=n_z).mean()
    std_a = log_a.rolling(n_z, min_periods=n_z).std()
    mean_b = log_b.rolling(n_z, min_periods=n_z).mean()
    std_b = log_b.rolling(n_z, min_periods=n_z).std()

    norm_a = (log_a - mean_a) / std_a
    norm_b = (log_b - mean_b) / std_b

    spread = norm_a - norm_b

    spread_mean = spread.rolling(n_z, min_periods=n_z).mean()
    spread_std = spread.rolling(n_z, min_periods=n_z).std()
    zscore = (spread - spread_mean) / spread_std
    zscore_prev = zscore.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["zscore_prev"] = zscore_prev
    return out


def generate_signals(df_a, df_b, n_z, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, n_z, umbral_z, umbral_salida, hold_max)
    z = ind["zscore"]
    z_prev = ind["zscore_prev"]

    valid = z.notna() & z_prev.notna()

    # Spread barato -> largo: z muy negativo y la dislocación ya deja de ensancharse
    # (el z actual es mayor -menos negativo- que el anterior)
    entradas_largo = valid & (z < -umbral_z) & (z > z_prev)

    # Spread caro -> corto: simétrico
    entradas_corto = valid & (z > umbral_z) & (z < z_prev)

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    zvals = z.values
    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values

    pos = 0  # 0 sin posicion, 1 largo, -1 corto
    bars_in_pos = 0

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_out = np.zeros(n, dtype=bool)
    entradas_corto_out = np.zeros(n, dtype=bool)

    for i in range(n):
        zc = zvals[i]
        has_z = not np.isnan(zc)

        if pos == 1:
            bars_in_pos += 1
            salida = False
            if has_z and zc > -umbral_salida:
                salida = True
            elif bars_in_pos >= hold_max:
                salida = True
            if salida:
                salidas_largo_arr[i] = True
                pos = 0
                bars_in_pos = 0
        elif pos == -1:
            bars_in_pos += 1
            salida = False
            if has_z and zc < umbral_salida:
                salida = True
            elif bars_in_pos >= hold_max:
                salida = True
            if salida:
                salidas_corto_arr[i] = True
                pos = 0
                bars_in_pos = 0

        if pos == 0:
            if entradas_largo_arr[i]:
                entradas_largo_out[i] = True
                pos = 1
                bars_in_pos = 0
            elif entradas_corto_arr[i]:
                entradas_corto_out[i] = True
                pos = -1
                bars_in_pos = 0

    entradas_largo_final = pd.Series(entradas_largo_out, index=idx)
    entradas_corto_final = pd.Series(entradas_corto_out, index=idx)
    salidas_largo_final = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto_final = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final