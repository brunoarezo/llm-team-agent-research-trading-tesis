import pandas as pd
import numpy as np

PARAM_SPACE = {
    "win": (40, 220, "int"),
    "z_ent": (1.0, 2.6, "float"),
    "z_sal": (0.1, 0.8, "float"),
    "hold_max": (10, 70, "int"),
    "z_stop": (3.0, 5.0, "float"),
}


def _compute(df_a, df_b, win):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread = spread.reindex(df_a.index)

    mean = spread.rolling(window=win, min_periods=win).mean()
    std = spread.rolling(window=win, min_periods=win).std(ddof=0)
    z = (spread - mean) / std

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_a = ret_a.rolling(window=win, min_periods=win).std(ddof=0)
    vol_b = ret_b.rolling(window=win, min_periods=win).std(ddof=0)
    avg_leg_vol = (vol_a + vol_b) / 2.0

    spread_diff = spread.diff()
    spread_vol = spread_diff.rolling(window=win, min_periods=win).std(ddof=0)

    return spread, mean, std, z, spread_vol, avg_leg_vol


def indicators(df_a, df_b, win, z_ent, z_sal, hold_max, z_stop):
    spread, mean, std, z, spread_vol, avg_leg_vol = _compute(df_a, df_b, win)

    vol_ratio_actual = spread_vol / avg_leg_vol

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["spread_vol"] = spread_vol
    out["avg_leg_vol"] = avg_leg_vol
    out["vol_ratio_actual"] = vol_ratio_actual
    return out


def generate_signals(df_a, df_b, win, z_ent, z_sal, hold_max, z_stop):
    vol_ratio = 0.85  # régimen de cointegración fijo dentro de PARAM_SPACE implícito en win

    spread, mean, std, z, spread_vol, avg_leg_vol = _compute(df_a, df_b, win)
    vol_ratio_actual = spread_vol / avg_leg_vol

    valid = z.notna() & vol_ratio_actual.notna()
    regime_ok = valid & (vol_ratio_actual < vol_ratio)

    n = len(df_a.index)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    regime_ok_vals = regime_ok.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok_i = regime_ok_vals[i]

        if position == 0:
            if np.isnan(zi):
                continue
            if ok_i and zi < -z_ent:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif ok_i and zi > z_ent:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = False
            if not np.isnan(zi):
                if abs(zi) < z_sal:
                    should_exit = True
                elif abs(zi) > z_stop:
                    should_exit = True
            if bars_in_pos >= hold_max:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short