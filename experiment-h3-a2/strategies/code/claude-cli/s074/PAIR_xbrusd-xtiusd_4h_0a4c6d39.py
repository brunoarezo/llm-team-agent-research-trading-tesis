import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (10, 100, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "min_disp": (0.0, 0.05, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, min_disp, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ratio = np.log(close_a) - np.log(close_b)
    roll_mean = ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    roll_std = ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    zscore = (ratio - roll_mean) / roll_std.replace(0.0, np.nan)
    disp = (ratio - roll_mean).abs()

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "zscore": zscore,
            "disp": disp,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, min_disp, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, min_disp, hold_max)
    idx = ind.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = ind["zscore"].values
    disp_vals = ind["disp"].values

    # la banda de salida siempre queda estrictamente más cerca de cero
    # que la banda de entrada, para que ambos parámetros sigan siendo libres
    # sin producir un cruce degenerado (salida antes de que exista entrada).
    exit_band = min(umbral_salida, umbral_z * 0.999)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]
        valid = not (np.isnan(zi) or np.isnan(di))

        if position == 0:
            if valid and zi < -umbral_z and di > min_disp:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and zi > umbral_z and di > min_disp:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if (valid and zi >= -exit_band) or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if (valid and zi <= exit_band) or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short