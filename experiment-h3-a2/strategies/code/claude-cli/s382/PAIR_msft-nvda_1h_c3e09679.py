import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "vol_len": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _ratio_zscore(df_a, df_b, z_len):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    ratio = close_a / close_b

    mean = ratio.rolling(window=z_len, min_periods=z_len).mean().shift(1)
    std = ratio.rolling(window=z_len, min_periods=z_len).std().shift(1)

    z = (ratio - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    return ratio, mean, std, z, common_idx


def indicators(df_a, df_b, z_len, vol_len, z_in, z_out, hold_max):
    ratio, mean, std, z, common_idx = _ratio_zscore(df_a, df_b, z_len)

    std_prev = std
    vol_median = std_prev.rolling(window=vol_len, min_periods=vol_len).median().shift(1)
    vol_ok = std_prev > vol_median

    out = pd.DataFrame(index=common_idx)
    out["ratio"] = ratio
    out["ratio_mean"] = mean
    out["ratio_std"] = std
    out["zscore"] = z
    out["vol_median"] = vol_median
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, z_len, vol_len, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_len, vol_len, z_in, z_out, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["zscore"]
    vol_ok = ind["vol_ok"].fillna(False)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Detectar fin de sesión regular: cambio de día calendario entre la barra
    # actual y la siguiente barra disponible (último registro de cada día).
    dates = pd.Series(idx.date, index=idx)
    is_last_of_day = dates != dates.shift(-1)
    is_last_of_day.iloc[-1] = True

    z_vals = z.values
    vol_vals = vol_ok.values
    last_day_vals = is_last_of_day.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valid = not (np.isnan(zi))

        if position != 0:
            bars_in_pos += 1

        exit_now = False
        if position == 1:
            if valid and zi >= -z_out:
                exit_now = True
            elif bars_in_pos >= hold_max:
                exit_now = True
            elif last_day_vals[i]:
                exit_now = True
            if exit_now:
                sal_l[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            if valid and zi <= z_out:
                exit_now = True
            elif bars_in_pos >= hold_max:
                exit_now = True
            elif last_day_vals[i]:
                exit_now = True
            if exit_now:
                sal_c[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0 and valid and vol_vals[i] and not last_day_vals[i]:
            if zi <= -z_in:
                ent_l[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_in:
                ent_c[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto