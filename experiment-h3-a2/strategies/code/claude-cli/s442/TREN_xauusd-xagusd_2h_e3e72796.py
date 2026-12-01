import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (10, 150, "int"),
    "vol_len": (20, 250, "int"),
    "enter_z": (0.2, 2.0, "float"),
    "exit_z": (-1.0, 0.8, "float"),
}


def _compute_z(df_a, df_b, trend_len, vol_len):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    r = np.log(close_a) - np.log(close_b)
    r_diff = r.diff()

    std_per_bar = r_diff.rolling(window=vol_len, min_periods=vol_len).std()
    vol_scaled = std_per_bar * np.sqrt(trend_len)

    momentum = r - r.shift(trend_len)
    z = momentum / vol_scaled

    out = pd.DataFrame(index=common_idx)
    out["r"] = r
    out["momentum"] = momentum
    out["vol_scaled"] = vol_scaled
    out["z"] = z
    return out


def indicators(df_a, df_b, trend_len, vol_len, enter_z, exit_z):
    out = _compute_z(df_a, df_b, trend_len, vol_len)
    return out


def generate_signals(df_a, df_b, trend_len, vol_len, enter_z, exit_z):
    out = _compute_z(df_a, df_b, trend_len, vol_len)
    z = out["z"]

    valid = z.notna()

    long_entry_cond = valid & (z >= enter_z)
    short_entry_cond = valid & (z <= -enter_z)
    exit_long_cond = valid & (z < exit_z)
    exit_short_cond = valid & (z > -exit_z)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    state = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread

    long_entry_arr = long_entry_cond.to_numpy()
    short_entry_arr = short_entry_cond.to_numpy()
    exit_long_arr = exit_long_cond.to_numpy()
    exit_short_arr = exit_short_cond.to_numpy()
    valid_arr = valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            continue

        if state == 1:
            if exit_long_arr[i]:
                sl[i] = True
                state = 0
        elif state == -1:
            if exit_short_arr[i]:
                sc[i] = True
                state = 0

        if state == 0:
            if long_entry_arr[i]:
                el[i] = True
                state = 1
            elif short_entry_arr[i]:
                ec[i] = True
                state = -1

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(sl, index=z.index)
    entradas_corto = pd.Series(ec, index=z.index)
    salidas_corto = pd.Series(sc, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto