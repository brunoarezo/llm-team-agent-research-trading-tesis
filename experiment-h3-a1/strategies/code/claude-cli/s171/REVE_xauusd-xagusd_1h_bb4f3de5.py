import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_n": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
    "vol_mult": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, lookback_n, entry_z, exit_z, hold_max, vol_mult):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    d = np.log(close_a) - np.log(close_b)
    mean_d = d.rolling(lookback_n, min_periods=lookback_n).mean()
    std_d = d.rolling(lookback_n, min_periods=lookback_n).std()
    z = (d - mean_d) / std_d

    vol_window = 5 * lookback_n
    vol_ref = std_d.rolling(vol_window, min_periods=vol_window).mean()
    regime_ok = std_d <= (vol_mult * vol_ref)

    out = pd.DataFrame(
        {
            "d": d,
            "mean_d": mean_d,
            "std_d": std_d,
            "z": z,
            "vol_ref": vol_ref,
            "regime_ok": regime_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback_n, entry_z, exit_z, hold_max, vol_mult):
    ind = indicators(df_a, df_b, lookback_n, entry_z, exit_z, hold_max, vol_mult)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    regime_ok = ind["regime_ok"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread (A caro/barato -> largo A, corto B), -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z[i]
        zi_valid = not np.isnan(zi)
        can_enter = zi_valid and bool(regime_ok[i])

        if position == 0:
            if can_enter and zi < -entry_z:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif can_enter and zi > entry_z:
                entradas_corto[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if (zi_valid and abs(zi) < exit_z) or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if (zi_valid and abs(zi) < exit_z) or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto