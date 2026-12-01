import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_bars": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore(df_a, df_b, lookback_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean = spread.rolling(window=lookback_bars, min_periods=lookback_bars).mean()
    std = spread.rolling(window=lookback_bars, min_periods=lookback_bars).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    valid = close_a.notna() & close_b.notna()

    return spread, mean, std, zscore, valid


def indicators(df_a, df_b, lookback_bars, entry_z, exit_z, hold_max):
    spread, mean, std, zscore, valid = _zscore(df_a, df_b, lookback_bars)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    out["valid_bar"] = valid

    return out


def generate_signals(df_a, df_b, lookback_bars, entry_z, exit_z, hold_max):
    spread, mean, std, zscore, valid = _zscore(df_a, df_b, lookback_bars)

    n = len(zscore)
    idx = zscore.index

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = zscore.to_numpy()
    valid_vals = valid.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]
        is_valid = bool(valid_vals[i]) and not np.isnan(z)

        if not is_valid:
            # Sin dato fiable en esta barra: no se opera, se mantiene el estado.
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if z <= -entry_z:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif z >= entry_z:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(z) < exit_z or bars_in_pos >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(z) < exit_z or bars_in_pos >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short