import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (100, 300, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (20, 120, "int"),
    "vol_mult": (1.2, 4.0, "float"),
}


def _spread_and_stats(df_a, df_b, z_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    mean_s = s.rolling(window=z_win, min_periods=z_win).mean()
    std_s = s.rolling(window=z_win, min_periods=z_win).std()

    z = (s - mean_s) / std_s

    ds = s.diff()
    vol_win = z_win
    rolling_vol = ds.rolling(window=vol_win, min_periods=vol_win).std()
    # mediana expandida (solo información pasada, sin usar el final de la serie)
    median_vol = rolling_vol.expanding(min_periods=vol_win).median()

    return s, mean_s, std_s, z, rolling_vol, median_vol


def indicators(df_a, df_b, z_win, z_in, z_out, hold_max, vol_mult):
    s, mean_s, std_s, z, rolling_vol, median_vol = _spread_and_stats(df_a, df_b, z_win)

    regime_ok = rolling_vol < (vol_mult * median_vol)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["spread_mean"] = mean_s
    out["spread_std"] = std_s
    out["zscore"] = z
    out["rolling_vol"] = rolling_vol
    out["median_vol"] = median_vol
    out["regime_ok"] = regime_ok
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, hold_max, vol_mult):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, hold_max, vol_mult)
    z = ind["zscore"]
    regime_ok = ind["regime_ok"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_stop = z_in + max(z_win / 100.0, 1.0)  # margen fijo derivado de z_win, no un parámetro libre extra

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    regime_vals = regime_ok.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        ok = regime_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if ok and zi <= -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif ok and zi >= z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = False

            if abs(zi) <= z_out:
                should_exit = True
            elif bars_in_pos >= hold_max:
                should_exit = True
            elif abs(zi) >= z_stop:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short