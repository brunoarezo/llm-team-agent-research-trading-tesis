import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (300, 600, "int"),
    "entry_z": (1.5, 3.0, "float"),
    "exit_z": (0.2, 1.0, "float"),
    "disloc_k": (0.5, 2.5, "float"),
    "hold_max": (10, 80, "int"),
}


def _compute_core(df_a, df_b, z_win, disloc_k):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean_s = spread.rolling(z_win, min_periods=z_win).mean()
    std_s = spread.rolling(z_win, min_periods=z_win).std(ddof=0)
    z = (spread - mean_s) / std_s.replace(0.0, np.nan)

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    ret_diff = ret_b - ret_a  # positivo: plata cae mas / sube menos que el oro en la barra

    ret_diff_std20 = ret_diff.rolling(20, min_periods=20).std(ddof=0)

    silver_lags = ret_diff > (disloc_k * ret_diff_std20)
    silver_leads = (-ret_diff) > (disloc_k * ret_diff_std20)

    spread_ret = spread.diff()
    vol20 = spread_ret.rolling(20, min_periods=20).std(ddof=0)
    vol_median500 = vol20.rolling(500, min_periods=100).median()

    return spread, mean_s, std_s, z, ret_diff, ret_diff_std20, silver_lags, silver_leads, vol20, vol_median500


def indicators(df_a, df_b, z_win, entry_z, exit_z, disloc_k, hold_max):
    (spread, mean_s, std_s, z, ret_diff, ret_diff_std20,
     silver_lags, silver_leads, vol20, vol_median500) = _compute_core(df_a, df_b, z_win, disloc_k)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["z"] = z
    out["ret_diff"] = ret_diff
    out["ret_diff_std20"] = ret_diff_std20
    out["silver_lags"] = silver_lags
    out["silver_leads"] = silver_leads
    out["vol20"] = vol20
    out["vol_median500"] = vol_median500
    return out


def generate_signals(df_a, df_b, z_win, entry_z, exit_z, disloc_k, hold_max):
    (spread, mean_s, std_s, z, ret_diff, ret_diff_std20,
     silver_lags, silver_leads, vol20, vol_median500) = _compute_core(df_a, df_b, z_win, disloc_k)

    vol_cap = 2.0
    vol_ok = vol20 <= (vol_cap * vol_median500)

    valid = z.notna() & vol20.notna() & vol_median500.notna() & ret_diff_std20.notna()

    n = len(df_a)
    idx = df_a.index

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z.values
    vol_ok_vals = vol_ok.values
    valid_vals = valid.values
    silver_lags_vals = silver_lags.values
    silver_leads_vals = silver_leads.values

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]
        ok = valid_vals[i] and vol_ok_vals[i]

        if position == 0:
            if ok and zv < -entry_z and silver_leads_vals[i]:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif ok and zv > entry_z and silver_lags_vals[i]:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_signal = False
            if not math.isnan(zv) and abs(zv) < exit_z:
                exit_signal = True
            if bars_in_pos >= hold_max:
                exit_signal = True

            if exit_signal:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits