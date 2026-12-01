import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "vol_win": (50, 400, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.2, "float"),
    "z_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, z_win, vol_win, z_in, z_out, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean_s = spread.rolling(z_win, min_periods=z_win).mean()
    std_s = spread.rolling(z_win, min_periods=z_win).std()

    z = (spread - mean_s) / std_s

    vol_median = std_s.rolling(vol_win, min_periods=vol_win).median()
    regime_ok = std_s > vol_median

    abs_z = z.abs()
    abs_z_prev = abs_z.shift(1)
    turning = abs_z < abs_z_prev

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["vol_median"] = vol_median
    out["regime_ok"] = regime_ok
    out["turning"] = turning

    return out


def generate_signals(df_a, df_b, z_win, vol_win, z_in, z_out, z_stop):
    ind = indicators(df_a, df_b, z_win, vol_win, z_in, z_out, z_stop)

    z = ind["z"]
    regime_ok = ind["regime_ok"].fillna(False)
    turning = ind["turning"].fillna(False)

    valid = z.notna()

    cheap = (z < -z_in) & regime_ok & turning & valid
    expensive = (z > z_in) & regime_ok & turning & valid

    converged = (z.abs() < z_out) & valid
    stopped = (z.abs() > z_stop) & valid

    entradas_largo = cheap
    entradas_corto = expensive

    salidas_largo = converged | stopped
    salidas_corto = converged | stopped

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto