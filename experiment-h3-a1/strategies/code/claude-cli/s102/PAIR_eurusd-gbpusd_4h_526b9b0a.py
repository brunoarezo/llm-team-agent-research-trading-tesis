import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_vol": (10, 80, "int"),
    "zscore_n": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, lookback_vol, zscore_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    vol_a = ret_a.rolling(lookback_vol).std()
    vol_b = ret_b.rolling(lookback_vol).std()

    norm_a = log_a / vol_a
    norm_b = log_b / vol_b

    mean_norm_a = norm_a.rolling(zscore_n).mean()
    std_norm_a = norm_a.rolling(zscore_n).std()
    z_a = (norm_a - mean_norm_a) / std_norm_a

    mean_norm_b = norm_b.rolling(zscore_n).mean()
    std_norm_b = norm_b.rolling(zscore_n).std()
    z_b = (norm_b - mean_norm_b) / std_norm_b

    spread = z_a - z_b

    mean_spread = spread.rolling(zscore_n).mean()
    std_spread = spread.rolling(zscore_n).std()
    zscore = (spread - mean_spread) / std_spread

    return norm_a, norm_b, spread, mean_spread, std_spread, zscore


def indicators(df_a, df_b, lookback_vol, zscore_n, entry_z, exit_z, hold_max):
    norm_a, norm_b, spread, mean_spread, std_spread, zscore = _spread_zscore(
        df_a, df_b, lookback_vol, zscore_n
    )

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["mean_spread"] = mean_spread
    out["std_spread"] = std_spread
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback_vol, zscore_n, entry_z, exit_z, hold_max):
    _, _, _, _, _, zscore = _spread_zscore(df_a, df_b, lookback_vol, zscore_n)

    n = len(zscore)
    entries_long = pd.Series(False, index=zscore.index)
    exits_long = pd.Series(False, index=zscore.index)
    entries_short = pd.Series(False, index=zscore.index)
    exits_short = pd.Series(False, index=zscore.index)

    valid = zscore.notna()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = zscore.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        z = z_vals[i]

        if position == 0:
            if z < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif z > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            should_exit = False

            if position == 1 and z > -exit_z:
                should_exit = True
            elif position == -1 and z < exit_z:
                should_exit = True

            if bars_in_trade >= hold_max:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short