import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (30, 250, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 1.2, "float"),
    "vol_mult": (0.5, 2.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _residual(df_a, df_b):
    # residuo = log(close_a) + log(close_b) ~ log(eurchf)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    resid = log_a + log_b
    return resid


def indicators(df_a, df_b, z_win, z_in, z_out, vol_mult, hold_max):
    resid = _residual(df_a, df_b)

    mean = resid.rolling(window=z_win, min_periods=z_win).mean()
    std = resid.rolling(window=z_win, min_periods=z_win).std(ddof=0)

    z = (resid - mean) / std.replace(0, np.nan)

    # Media móvil de la desviación típica (sobre los últimos 250 valores de std) para detectar expansión de volatilidad
    std_avg_250 = std.rolling(window=250, min_periods=z_win).mean()
    stable = std < (vol_mult * std_avg_250)

    out = pd.DataFrame(index=resid.index)
    out["resid"] = resid
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["std_avg_250"] = std_avg_250
    out["stable"] = stable

    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, vol_mult, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, vol_mult, hold_max)
    z = ind["z"]
    stable = ind["stable"].fillna(False)

    valid = z.notna()

    long_entry_raw = valid & stable & (z < -z_in)
    short_entry_raw = valid & stable & (z > z_in)

    n = len(z)
    long_entries = pd.Series(False, index=z.index)
    long_exits = pd.Series(False, index=z.index)
    short_entries = pd.Series(False, index=z.index)
    short_exits = pd.Series(False, index=z.index)

    position = 0  # 0 = sin posición, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    long_raw_vals = long_entry_raw.values
    short_raw_vals = short_entry_raw.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            # sin dato válido de z: no se puede evaluar entrada/salida, mantener estado
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]

        if position == 0:
            if long_raw_vals[i]:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_raw_vals[i]:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits