import numpy as np
import pandas as pd

PARAM_SPACE = {
    "zscore_window": (30, 300, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_window": (10, 80, "int"),
    "vol_ref": (100, 800, "int"),
}


def _spread_and_stats(df_a, df_b, zscore_window, vol_window, vol_ref):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    mean = log_spread.rolling(zscore_window, min_periods=zscore_window).mean()
    std = log_spread.rolling(zscore_window, min_periods=zscore_window).std()
    zscore = (log_spread - mean) / std.replace(0.0, np.nan)

    ret_a = np.log(close_a) - np.log(close_a.shift(1))
    realized_vol = ret_a.rolling(vol_window, min_periods=vol_window).std()
    vol_median_ref = realized_vol.rolling(vol_ref, min_periods=vol_ref).median()
    regime_on = realized_vol > vol_median_ref

    return log_spread, mean, std, zscore, realized_vol, vol_median_ref, regime_on


def indicators(df_a, df_b, zscore_window, entry_z, exit_z, vol_window, vol_ref):
    (log_spread, mean, std, zscore,
     realized_vol, vol_median_ref, regime_on) = _spread_and_stats(
        df_a, df_b, zscore_window, vol_window, vol_ref
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_median_ref"] = vol_median_ref
    out["regime_on"] = regime_on
    return out


def generate_signals(df_a, df_b, zscore_window, entry_z, exit_z, vol_window, vol_ref):
    (log_spread, mean, std, zscore,
     realized_vol, vol_median_ref, regime_on) = _spread_and_stats(
        df_a, df_b, zscore_window, vol_window, vol_ref
    )

    valid = zscore.notna() & regime_on.notna()

    long_entry_raw = valid & regime_on & (zscore < -entry_z)
    short_entry_raw = valid & regime_on & (zscore > entry_z)

    exit_signal = zscore.notna() & (zscore.abs() < exit_z)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread

    long_entry_arr = long_entry_raw.to_numpy()
    short_entry_arr = short_entry_raw.to_numpy()
    exit_arr = exit_signal.to_numpy()
    zscore_arr = zscore.to_numpy()

    for i in range(n):
        z = zscore_arr[i]
        if position == 0:
            if long_entry_arr[i] and not short_entry_arr[i]:
                entradas_largo.iloc[i] = True
                position = 1
            elif short_entry_arr[i] and not long_entry_arr[i]:
                entradas_corto.iloc[i] = True
                position = -1
        elif position == 1:
            if not np.isnan(z) and (exit_arr[i] or z >= entry_z):
                salidas_largo.iloc[i] = True
                position = 0
        elif position == -1:
            if not np.isnan(z) and (exit_arr[i] or z <= -entry_z):
                salidas_corto.iloc[i] = True
                position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto