import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "mult_rango": (1.0, 3.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df_a, df_b, z_win, z_in, z_out, mult_rango, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    mean_s = s.rolling(window=z_win, min_periods=z_win).mean()
    std_s = s.rolling(window=z_win, min_periods=z_win).std()
    z = (s - mean_s) / std_s

    tr_a = _true_range(df_a)
    tr_b = _true_range(df_b)
    atr_a = tr_a.rolling(window=20, min_periods=20).mean()
    atr_b = tr_b.rolling(window=20, min_periods=20).mean()

    expansion_a = tr_a > (mult_rango * atr_a)
    expansion_b = tr_b > (mult_rango * atr_b)
    expansion = expansion_a | expansion_b

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["tr_a"] = tr_a
    out["tr_b"] = tr_b
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["expansion"] = expansion

    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, mult_rango, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, mult_rango, hold_max)
    z = ind["z"]
    expansion = ind["expansion"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & expansion.notna()

    raw_long_entry = (z < -z_in) & expansion & valid
    raw_short_entry = (z > z_in) & expansion & valid
    exit_condition = z.abs() < z_out

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    exit_vals = exit_condition.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values
    valid_vals = valid.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if long_entry_vals[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif short_entry_vals[i]:
                position = -1
                bars_in_pos = 0
                ec[i] = True
        elif position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                sl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                sc[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto