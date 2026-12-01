import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 200, "int"),
    "z_len": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _common_log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    log_a = np.log(df_a.loc[idx, "close"])
    log_b = np.log(df_b.loc[idx, "close"])
    spread = log_a - log_b
    return idx, spread


def indicators(df_a, df_b, ma_len, z_len, z_entry, z_exit, hold_max):
    idx, spread = _common_log_spread(df_a, df_b)

    spread_ma = spread.rolling(window=ma_len, min_periods=ma_len).mean()
    diff = spread - spread_ma
    diff_std = diff.rolling(window=z_len, min_periods=z_len).std()

    zscore = diff / diff_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_ma": spread_ma,
            "diff": diff,
            "diff_std": diff_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ma_len, z_len, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ma_len, z_len, z_entry, z_exit, hold_max)
    idx = ind.index
    z = ind["zscore"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_blowup = 3.0 * z_entry

    state = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    for i in range(len(idx)):
        if not valid[i]:
            continue
        zi = z_vals[i]

        if state == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if zi > -z_exit or zi < -z_blowup or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if zi < z_exit or zi > z_blowup or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto