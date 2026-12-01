import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (3, 30, "int"),
    "lookback_std": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_ret, lookback_std, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(n_ret)
    r_b = log_b - log_b.shift(n_ret)

    d = r_a - r_b
    std_d = d.rolling(lookback_std, min_periods=lookback_std).std()
    zd = d / std_d

    same_sign = (np.sign(r_a) == np.sign(r_b)) & (r_a != 0) & (r_b != 0)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "d": d,
            "std_d": std_d,
            "zd": zd,
            "cosign": same_sign.astype(int),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_ret, lookback_std, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n_ret, lookback_std, z_entry, z_exit, hold_max)
    zd = ind["zd"]
    cosign = ind["cosign"].astype(bool)

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(len(idx)):
        z = zd.iloc[i]
        cs = cosign.iloc[i]

        if pd.isna(z):
            continue

        if position == 0:
            if cs and z < -z_entry:
                position = 1
                bars_in_pos = 0
                entradas_largo.iloc[i] = True
            elif cs and z > z_entry:
                position = -1
                bars_in_pos = 0
                entradas_corto.iloc[i] = True
        else:
            bars_in_pos += 1
            if position == 1:
                if z >= -z_exit or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if z <= z_exit or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto