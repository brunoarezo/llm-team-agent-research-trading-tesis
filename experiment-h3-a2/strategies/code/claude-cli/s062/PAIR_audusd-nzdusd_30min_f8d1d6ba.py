import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (3, 20, "int"),
    "n_vol": (20, 200, "int"),
    "k_ent": (1.0, 3.5, "float"),
    "k_sal": (0.0, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, n_ret, n_vol, k_ent, k_sal, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    # Retornos logarítmicos de N barras CERRADAS (sin adelanto de información).
    r_a = np.log(close_a / close_a.shift(n_ret))
    r_n = np.log(close_b / close_b.shift(n_ret))

    d = r_a - r_n
    sigma_d = d.rolling(window=n_vol, min_periods=n_vol).std()

    z = d / sigma_d.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_n": r_n,
            "d": d,
            "sigma_d": sigma_d,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_ret, n_vol, k_ent, k_sal, hold_max):
    ind = indicators(df_a, df_b, n_ret, n_vol, k_ent, k_sal, hold_max)
    idx = ind.index

    d = ind["d"]
    sigma_d = ind["sigma_d"]

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (compra A / vende B), -1 = corto spread
    bars_in_pos = 0

    for t in idx:
        dt = d.loc[t]
        sdt = sigma_d.loc[t]

        if pd.isna(dt) or pd.isna(sdt) or sdt == 0.0:
            continue

        if position == 0:
            if dt <= -k_ent * sdt:
                entries_long.loc[t] = True
                position = 1
                bars_in_pos = 0
            elif dt >= k_ent * sdt:
                entries_short.loc[t] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            # convergencia: d cruza de vuelta hacia el lado contrario al de entrada
            if dt >= k_sal * sdt:
                exits_long.loc[t] = True
                position = 0
                bars_in_pos = 0
            elif bars_in_pos >= hold_max:
                exits_long.loc[t] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if dt <= -k_sal * sdt:
                exits_short.loc[t] = True
                position = 0
                bars_in_pos = 0
            elif bars_in_pos >= hold_max:
                exits_short.loc[t] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short