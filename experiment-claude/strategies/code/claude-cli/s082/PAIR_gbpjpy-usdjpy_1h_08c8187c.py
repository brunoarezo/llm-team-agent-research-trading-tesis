import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_bars": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_bars": (5, 100, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}

_REALIZED_VOL_WINDOW = 20  # ventana fija de vol realizada, fijada por el diseño de la idea


def indicators(df_a, df_b, lookback_bars, z_entry, z_exit, hold_bars, vol_cap):
    """
    df_a = gbpjpy, df_b = usdjpy.
    Ratio = log(gbpjpy) - log(usdjpy) (equivale a log(gbpjpy/usdjpy) = log(gbpusd) residual).
    Todo el cálculo es causal: solo rolling/diff/ffill hacia atrás.
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    roll_mean = log_ratio.rolling(lookback_bars, min_periods=lookback_bars).mean()
    roll_std = log_ratio.rolling(lookback_bars, min_periods=lookback_bars).std()
    roll_std_safe = roll_std.replace(0.0, np.nan)
    zscore = (log_ratio - roll_mean) / roll_std_safe

    realized_vol = log_ratio.diff().rolling(
        _REALIZED_VOL_WINDOW, min_periods=_REALIZED_VOL_WINDOW
    ).std()
    median_vol = realized_vol.rolling(lookback_bars, min_periods=lookback_bars).median()
    median_vol_safe = median_vol.replace(0.0, np.nan)
    vol_ratio = realized_vol / median_vol_safe

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["roll_mean"] = roll_mean
    out["roll_std"] = roll_std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["median_vol"] = median_vol
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, lookback_bars, z_entry, z_exit, hold_bars, vol_cap):
    ind = indicators(df_a, df_b, lookback_bars, z_entry, z_exit, hold_bars, vol_cap)
    zscore = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    vol_ok = (vol_ratio <= vol_cap).fillna(False)

    raw_long_entry = ((zscore < -z_entry) & vol_ok).fillna(False)
    raw_short_entry = ((zscore > z_entry) & vol_ok).fillna(False)

    entry_any = raw_long_entry | raw_short_entry

    n = len(zscore)
    idx_arr = np.arange(n)

    # Dirección de la última entrada conocida hasta la barra actual (causal, ffill hacia el pasado)
    direction_raw = pd.Series(np.nan, index=zscore.index)
    direction_raw[raw_long_entry] = 1.0
    direction_raw[raw_short_entry] = -1.0
    direction = direction_raw.ffill()

    # Barras transcurridas desde la última entrada conocida (causal)
    entry_pos = pd.Series(
        np.where(entry_any.to_numpy(), idx_arr, np.nan), index=zscore.index
    ).ffill()
    bars_since_entry = pd.Series(idx_arr, index=zscore.index) - entry_pos

    within_band = (zscore.abs() < z_exit).fillna(False)
    time_up = (bars_since_entry >= hold_bars).fillna(False)

    exit_condition = (within_band | time_up) & (~entry_any)

    long_exits = (exit_condition & (direction == 1.0)).fillna(False)
    short_exits = (exit_condition & (direction == -1.0)).fillna(False)

    long_entries = raw_long_entry
    short_entries = raw_short_entry

    return long_entries, long_exits, short_entries, short_exits