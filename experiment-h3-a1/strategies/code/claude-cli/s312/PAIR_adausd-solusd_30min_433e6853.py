import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 300, "int"),
    "vol_pct_min": (5.0, 40.0, "float"),
}


def _log_ratio(df_a, df_b):
    close_a = df_a["close"]
    close_b = df_b["close"]
    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_index]
    close_b = close_b.loc[common_index]
    r = np.log(close_a) - np.log(close_b)
    return r


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_pct_min):
    r = _log_ratio(df_a, df_b)

    mean_r = r.rolling(window=z_win, min_periods=z_win).mean()
    std_r = r.rolling(window=z_win, min_periods=z_win).std()

    z = (r - mean_r) / std_r

    # Percentil móvil (usando solo datos pasados, ventana de 500 barras) del std_r actual
    std_pct_rank = std_r.rolling(window=500, min_periods=z_win).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(
        {
            "log_ratio": r,
            "mean_r": mean_r,
            "std_r": std_r,
            "z": z,
            "std_pct_rank": std_pct_rank,
        },
        index=r.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_pct_min):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_pct_min)
    z = ind["z"]
    std_pct_rank = ind["std_pct_rank"]

    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    vol_thresh = vol_pct_min / 100.0

    z_vals = z.to_numpy()
    rank_vals = std_pct_rank.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]
        ranki = rank_vals[i]

        if np.isnan(zi) or np.isnan(ranki):
            continue

        if position == 0:
            vol_ok = ranki > vol_thresh
            if vol_ok and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif vol_ok and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if abs(zi) < z_exit or bars_in_position >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(zi) < z_exit or bars_in_position >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short