import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "vol_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _core(df_a, df_b, z_win, vol_win, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std(ddof=0)
    std_safe = std.replace(0, np.nan)

    z = (log_ratio - mean) / std_safe

    vol_median = std.rolling(window=vol_win, min_periods=vol_win).median()
    amplitud_ok = std >= vol_median

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_median"] = vol_median
    out["amplitud_ok"] = amplitud_ok
    return out


def indicators(df_a, df_b, z_win, vol_win, z_in, z_out, hold_max):
    return _core(df_a, df_b, z_win, vol_win, z_in, z_out, hold_max)


def generate_signals(df_a, df_b, z_win, vol_win, z_in, z_out, hold_max):
    ind = _core(df_a, df_b, z_win, vol_win, z_in, z_out, hold_max)
    z = ind["z"]
    amplitud_ok = ind["amplitud_ok"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    amp_vals = amplitud_ok.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    en_l = np.zeros(n, dtype=bool)
    sa_l = np.zeros(n, dtype=bool)
    en_c = np.zeros(n, dtype=bool)
    sa_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        if position == 0:
            if valid and amp_vals[i]:
                if zi <= -z_in:
                    position = 1
                    bars_in_pos = 0
                    en_l[i] = True
                elif zi >= z_in:
                    position = -1
                    bars_in_pos = 0
                    en_c[i] = True
        elif position == 1:
            bars_in_pos += 1
            if (valid and zi >= -z_out) or bars_in_pos >= hold_max:
                sa_l[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (valid and zi <= z_out) or bars_in_pos >= hold_max:
                sa_c[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(en_l, index=z.index)
    salidas_largo = pd.Series(sa_l, index=z.index)
    entradas_corto = pd.Series(en_c, index=z.index)
    salidas_corto = pd.Series(sa_c, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto