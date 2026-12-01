import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (60, 400, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "max_bars": (20, 150, "int"),
}


def _residual(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).reindex(df_a.index)
    return r


def indicators(df_a, df_b, lookback, z_in, z_out, z_stop, max_bars):
    r = _residual(df_a, df_b)

    mean_r = r.rolling(lookback, min_periods=lookback).mean()
    std_r = r.rolling(lookback, min_periods=lookback).std(ddof=0)

    z = (r - mean_r) / std_r.replace(0.0, np.nan)

    activity_median = std_r.rolling(250, min_periods=250).median()
    active = std_r > activity_median

    out = pd.DataFrame(index=df_a.index)
    out["residual"] = r
    out["mean_residual"] = mean_r
    out["std_residual"] = std_r
    out["zscore"] = z
    out["activity_median"] = activity_median
    out["active"] = active.astype(float)

    return out


def generate_signals(df_a, df_b, lookback, z_in, z_out, z_stop, max_bars):
    ind = indicators(df_a, df_b, lookback, z_in, z_out, z_stop, max_bars)
    z = ind["zscore"]
    active = ind["active"].fillna(False).astype(bool)

    valid = z.notna()

    raw_long_entry = (z < -z_in) & active & valid
    raw_short_entry = (z > z_in) & active & valid

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = z.values
    long_in = raw_long_entry.values
    short_in = raw_short_entry.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]
        has_z = valid_vals[i]

        if position == 0:
            if long_in[i]:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_trade = 0
            elif short_in[i]:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            exit_now = False
            if has_z:
                if zi >= -z_out:
                    exit_now = True
                elif zi <= -z_stop:
                    exit_now = True
            if bars_in_trade >= max_bars:
                exit_now = True
            if exit_now:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            exit_now = False
            if has_z:
                if zi <= z_out:
                    exit_now = True
                elif zi >= z_stop:
                    exit_now = True
            if bars_in_trade >= max_bars:
                exit_now = True
            if exit_now:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto