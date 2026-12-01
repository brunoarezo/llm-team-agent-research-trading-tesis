import pandas as pd
import numpy as np

PARAM_SPACE = {
    "zscore_len": (30, 300, "int"),
    "z_entry": (0.5, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, zscore_len, z_entry, z_exit, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_index]
    close_b = close_b.loc[common_index]

    log_spread = np.log(close_a) - np.log(close_b)

    mean = log_spread.rolling(window=zscore_len, min_periods=zscore_len).mean()
    std = log_spread.rolling(window=zscore_len, min_periods=zscore_len).std()

    zscore = (log_spread - mean) / std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=common_index)
    out["log_spread"] = log_spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, zscore_len, z_entry, z_exit, max_hold):
    ind = indicators(df_a, df_b, zscore_len, z_entry, z_exit, max_hold)
    idx = ind.index
    z = ind["zscore"]

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    z_values = z.to_numpy()

    for i in range(len(idx)):
        zi = z_values[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_entry:
                long_entries.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif zi >= z_entry:
                short_entries.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if position == 1:
                if abs(zi) <= z_exit or bars_in_trade >= max_hold:
                    long_exits.iloc[i] = True
                    position = 0
                    bars_in_trade = 0
            elif position == -1:
                if abs(zi) <= z_exit or bars_in_trade >= max_hold:
                    short_exits.iloc[i] = True
                    position = 0
                    bars_in_trade = 0

    return long_entries, long_exits, short_entries, short_exits