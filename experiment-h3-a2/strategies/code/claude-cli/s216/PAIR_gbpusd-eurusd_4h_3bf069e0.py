import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),          # ventana lenta para media/desv. del spread y para la mediana de rango
    "z_entrada": (1.0, 3.0, "float"), # umbral de z-score para considerar el spread barato/caro
    "z_salida": (0.0, 1.0, "float"),  # banda alrededor de cero a la que debe volver el z-score para salir
    "exp_mult": (1.0, 3.0, "float"),  # múltiplo de la mediana de rango que define "expansión" (flujo)
    "hold_max": (5, 80, "int"),       # número máximo de barras que se mantiene una posición abierta
}


def _align(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx]


def indicators(df_a, df_b, z_n, z_entrada, z_salida, exp_mult, hold_max):
    # df_a = gbpusd, df_b = eurusd
    a, b = _align(df_a, df_b)

    log_spread = np.log(a["close"]) - np.log(b["close"])

    spread_mean = log_spread.rolling(z_n, min_periods=z_n).mean()
    spread_std = log_spread.rolling(z_n, min_periods=z_n).std()
    spread_std_safe = spread_std.replace(0.0, np.nan)
    zscore = (log_spread - spread_mean) / spread_std_safe

    # rango de la barra de gbpusd y su mediana histórica (sin incluir la barra actual)
    range_a = a["high"] - a["low"]
    median_range_a = range_a.shift(1).rolling(z_n, min_periods=z_n).median()
    expansion = range_a > (exp_mult * median_range_a)

    out = pd.DataFrame(index=a.index)
    out["log_spread"] = log_spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["range_gbpusd"] = range_a
    out["median_range_gbpusd"] = median_range_a
    out["expansion"] = expansion
    out["umbral_entrada_largo"] = -z_entrada
    out["umbral_entrada_corto"] = z_entrada
    out["umbral_salida_largo"] = -z_salida
    out["umbral_salida_corto"] = z_salida
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, exp_mult, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, exp_mult, hold_max)

    zscore = ind["zscore"]
    expansion = ind["expansion"]
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0
    prev_z = np.nan

    z_vals = zscore.to_numpy()
    exp_vals = expansion.to_numpy()

    for i in range(n):
        z = z_vals[i]
        exp_flag = bool(exp_vals[i]) if not pd.isna(exp_vals[i]) else False

        if np.isnan(z):
            prev_z = z
            continue

        if position == 0:
            if z < -z_entrada and exp_flag:
                entradas_largo.iat[i] = True
                position = 1
                bars_held = 0
            elif z > z_entrada and exp_flag:
                entradas_corto.iat[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                cross_back = (not np.isnan(prev_z)) and (prev_z < -z_salida) and (z >= -z_salida)
                if cross_back or bars_held >= hold_max:
                    salidas_largo.iat[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                cross_back = (not np.isnan(prev_z)) and (prev_z > z_salida) and (z <= z_salida)
                if cross_back or bars_held >= hold_max:
                    salidas_corto.iat[i] = True
                    position = 0
                    bars_held = 0

        prev_z = z

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto