import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "reg_win": (50, 400, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, reg_win, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std()

    z = (log_ratio - mean) / std.replace(0.0, np.nan)

    # Régimen de volatilidad del residuo: la desviación típica actual
    # comparada con su propia mediana histórica (solo pasado)
    std_median = std.rolling(window=reg_win, min_periods=reg_win).median()
    high_vol_regime = std > std_median

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean": mean,
            "std": std,
            "z": z,
            "std_median": std_median,
            "high_vol_regime": high_vol_regime,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, reg_win, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, reg_win, hold_max)
    z = ind["z"]
    regime = ind["high_vol_regime"].fillna(False)

    valid = z.notna()

    cheap = valid & regime & (z < -z_in)
    expensive = valid & regime & (z > z_in)

    exit_zone = valid & (z.abs() < z_out)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    exit_vals = exit_zone.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if cheap_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            hit_time_stop = bars_in_pos >= hold_max
            if position == 1:
                if exit_vals[i] or hit_time_stop:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if exit_vals[i] or hit_time_stop:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto