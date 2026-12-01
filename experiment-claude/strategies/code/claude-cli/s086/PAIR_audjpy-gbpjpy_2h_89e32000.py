import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_anchor": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, n_anchor, entry_z, stop_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(n_anchor, min_periods=n_anchor).mean()
    std_a = log_a.rolling(n_anchor, min_periods=n_anchor).std()
    mean_b = log_b.rolling(n_anchor, min_periods=n_anchor).mean()
    std_b = log_b.rolling(n_anchor, min_periods=n_anchor).std()

    z_a = (log_a - mean_a) / std_a.replace(0, np.nan)
    z_b = (log_b - mean_b) / std_b.replace(0, np.nan)

    spread = z_a - z_b

    vol_short = spread.rolling(n_anchor, min_periods=n_anchor).std()
    vol_long_window = 4 * n_anchor
    vol_median_long = vol_short.rolling(vol_long_window, min_periods=vol_long_window).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_prev"] = spread.shift(1)
    out["vol_short"] = vol_short
    out["vol_median_long"] = vol_median_long
    out["vol_ok"] = vol_short > vol_median_long

    return out


def generate_signals(df_a, df_b, n_anchor, entry_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, n_anchor, entry_z, stop_z, hold_max)
    spread = ind["spread"]
    spread_prev = ind["spread_prev"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = spread.notna() & spread_prev.notna()

    cross_down_entry = valid & vol_ok & (spread < -entry_z) & (spread_prev >= -entry_z)
    cross_up_entry = valid & vol_ok & (spread > entry_z) & (spread_prev <= entry_z)

    n = len(spread)
    long_entries = pd.Series(False, index=spread.index)
    short_entries = pd.Series(False, index=spread.index)
    long_exits = pd.Series(False, index=spread.index)
    short_exits = pd.Series(False, index=spread.index)

    spread_vals = spread.values
    cross_down_vals = cross_down_entry.values
    cross_up_vals = cross_up_entry.values

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    awaiting_zero_cross = False  # tras salida por stop u hold_max, esperar cruce por cero antes de reentrar

    for i in range(n):
        s = spread_vals[i]

        if np.isnan(s):
            continue

        if state == 0:
            # Si estabamos esperando el cruce por cero tras una salida forzada
            if awaiting_zero_cross:
                s_prev = spread_prev.values[i]
                if not np.isnan(s_prev):
                    crossed_zero = (s_prev > 0 and s <= 0) or (s_prev < 0 and s >= 0) or s == 0
                    if crossed_zero:
                        awaiting_zero_cross = False
                # mientras se espera el cruce por cero no se generan nuevas entradas
            if not awaiting_zero_cross:
                if cross_down_vals[i]:
                    long_entries.iloc[i] = True
                    state = 1
                    bars_in_pos = 0
                elif cross_up_vals[i]:
                    short_entries.iloc[i] = True
                    state = -1
                    bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if s >= 0:
                long_exits.iloc[i] = True
                state = 0
                bars_in_pos = 0
                awaiting_zero_cross = False
            elif s < -stop_z or bars_in_pos >= hold_max:
                long_exits.iloc[i] = True
                state = 0
                bars_in_pos = 0
                awaiting_zero_cross = True
        elif state == -1:
            bars_in_pos += 1
            if s <= 0:
                short_exits.iloc[i] = True
                state = 0
                bars_in_pos = 0
                awaiting_zero_cross = False
            elif s > stop_z or bars_in_pos >= hold_max:
                short_exits.iloc[i] = True
                state = 0
                bars_in_pos = 0
                awaiting_zero_cross = True

    return long_entries, long_exits, short_entries, short_exits