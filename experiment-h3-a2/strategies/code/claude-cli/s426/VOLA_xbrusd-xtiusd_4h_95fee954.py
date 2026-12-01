import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (5, 40, "int"),
    "z_window": (30, 150, "int"),
    "z_entry": (0.5, 3.0, "float"),
    "z_exit": (-0.5, 1.5, "float"),
    "hold_max": (5, 40, "int"),
}


def _realized_vol(df, vol_window):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    return log_ret.rolling(vol_window).std()


def indicators(df_a, df_b, vol_window, z_window, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    rv_a = _realized_vol(a, vol_window)
    rv_b = _realized_vol(b, vol_window)

    r = np.log(rv_a / rv_b)
    mean_r = r.rolling(z_window).mean()
    std_r = r.rolling(z_window).std()
    z = (r - mean_r) / std_r

    out = pd.DataFrame(index=idx)
    out["rv_a"] = rv_a
    out["rv_b"] = rv_b
    out["r"] = r
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["z"] = z
    return out


def generate_signals(df_a, df_b, vol_window, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, vol_window, z_window, z_entry, z_exit, hold_max)
    z = ind["z"]
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread (a es rv_a aqui representa df_a vs df_b), -1 = short
    bars_in_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi > z_entry:
                # WTI (df_b, asumido pata B) concentra volatilidad idiosincratica
                # -> spread barato: largo A (xbrusd), corto B (xtiusd)
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi < -z_entry:
                # simetrico: si la pata A concentra la volatilidad relativa,
                # el spread esta caro en sentido inverso -> corto el spread
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi < z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi > -z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short