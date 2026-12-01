import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_bars": (5, 100, "int"),
    "vol_percentile": (0.05, 0.35, "float"),
}

_VOL_RANK_WINDOW = 500  # ventana fija para el percentil de volatilidad del spread


def _percentile_of_last(x):
    # percentil (0-1) del último valor de la ventana respecto a la propia ventana
    last = x[-1]
    if np.isnan(last):
        return np.nan
    return np.mean(x <= last)


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_bars, vol_percentile):
    common_index = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(common_index)
    close_b = df_b["close"].reindex(common_index)

    ratio = np.log(close_a) - np.log(close_b)
    mean = ratio.rolling(lookback, min_periods=lookback).mean()
    std = ratio.rolling(lookback, min_periods=lookback).std()
    z = (ratio - mean) / std

    std_rank = std.rolling(_VOL_RANK_WINDOW, min_periods=lookback).apply(
        _percentile_of_last, raw=True
    )

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "ratio_mean": mean,
            "ratio_std": std,
            "z": z,
            "std_percentile": std_rank,
        },
        index=common_index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_bars, vol_percentile):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, max_bars, vol_percentile)
    n = len(ind)

    z_arr = ind["z"].to_numpy()
    rank_arr = ind["std_percentile"].to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_arr[i]
        ranki = rank_arr[i]
        valid = not (np.isnan(zi) or np.isnan(ranki))

        if position == 0:
            if valid and ranki > vol_percentile:
                if zi < -entry_z:
                    entries_long[i] = True
                    position = 1
                    bars_held = 0
                elif zi > entry_z:
                    entries_short[i] = True
                    position = -1
                    bars_held = 0
        else:
            bars_held += 1
            exit_now = (valid and abs(zi) < exit_z) or (bars_held >= max_bars)
            if exit_now:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_held = 0

    idx = ind.index
    return (
        pd.Series(entries_long, index=idx, name="entries_long"),
        pd.Series(exits_long, index=idx, name="exits_long"),
        pd.Series(entries_short, index=idx, name="entries_short"),
        pd.Series(exits_short, index=idx, name="exits_short"),
    )