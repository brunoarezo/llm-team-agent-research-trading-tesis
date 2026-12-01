import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "comp_max": (0.4, 1.0, "float"),
}


def _compute_core(df_a, df_b, lookback_bars, comp_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    mean_r = r.shift(1).rolling(window=lookback_bars, min_periods=lookback_bars).mean()
    std_r = r.shift(1).rolling(window=lookback_bars, min_periods=lookback_bars).std()

    z = (r - mean_r) / std_r

    ret_r = r.diff()

    vol_corta = max(5, lookback_bars // 4)
    vol_larga = max(vol_corta * 4, lookback_bars * 2)

    vol_c = ret_r.shift(1).rolling(window=vol_corta, min_periods=vol_corta).std()
    vol_l = ret_r.shift(1).rolling(window=vol_larga, min_periods=vol_larga).std()

    comprimido = vol_c < (comp_max * vol_l)

    return r, mean_r, std_r, z, vol_c, vol_l, comprimido


def indicators(df_a, df_b, lookback_bars, entry_z, exit_z, hold_max, comp_max):
    r, mean_r, std_r, z, vol_c, vol_l, comprimido = _compute_core(
        df_a, df_b, lookback_bars, comp_max
    )

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["z"] = z
    out["vol_corta"] = vol_c
    out["vol_larga"] = vol_l
    out["comprimido"] = comprimido.astype(float)

    return out


def generate_signals(df_a, df_b, lookback_bars, entry_z, exit_z, hold_max, comp_max):
    r, mean_r, std_r, z, vol_c, vol_l, comprimido = _compute_core(
        df_a, df_b, lookback_bars, comp_max
    )

    stop_z = entry_z + max(exit_z, 0.5)

    valid = z.notna() & comprimido.notna()
    comprimido_bool = comprimido.fillna(False).astype(bool)

    long_entry_raw = valid & comprimido_bool & (z < -entry_z)
    short_entry_raw = valid & comprimido_bool & (z > entry_z)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    long_entry_vals = long_entry_raw.values
    short_entry_vals = short_entry_raw.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        is_valid = valid_vals[i]

        if position == 0:
            if long_entry_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            if is_valid:
                if abs(zi) < exit_z:
                    exit_now = True
                elif abs(zi) > stop_z:
                    exit_now = True

            if bars_in_pos >= hold_max:
                exit_now = True

            if exit_now:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto