import numpy as np
import pandas as pd

PARAM_SPACE = {
    "zscore_window": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "min_vol_pct": (0.1, 0.9, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, zscore_window, entry_z, exit_z, min_vol_pct, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    idx = log_a.index.intersection(log_b.index)
    log_a = log_a.loc[idx]
    log_b = log_b.loc[idx]

    spread = log_a - log_b
    mean = spread.rolling(zscore_window, min_periods=zscore_window).mean()
    std = spread.rolling(zscore_window, min_periods=zscore_window).std()
    z = (spread - mean) / std.replace(0.0, np.nan)

    # percentil rolling (usando solo datos pasados) de la desviacion actual
    # dentro de sus ultimas 500 barras, sin mirar hacia el futuro.
    vol_window = 500
    vol_pct_rank = std.rolling(vol_window, min_periods=zscore_window).apply(
        lambda w: (w <= w[-1]).mean() if not np.isnan(w[-1]) else np.nan,
        raw=True,
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "z": z,
            "vol_pct_rank": vol_pct_rank,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, zscore_window, entry_z, exit_z, min_vol_pct, hold_max):
    ind = indicators(df_a, df_b, zscore_window, entry_z, exit_z, min_vol_pct, hold_max)

    z = ind["z"]
    vol_ok = ind["vol_pct_rank"] >= min_vol_pct

    valid = z.notna() & vol_ok

    raw_long_entry = valid & (z <= -entry_z)
    raw_short_entry = valid & (z >= entry_z)
    exit_condition = z.abs() <= exit_z

    n = len(z)
    long_entries = pd.Series(False, index=z.index)
    short_entries = pd.Series(False, index=z.index)
    long_exits = pd.Series(False, index=z.index)
    short_exits = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    exit_vals = exit_condition.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values

    for i in range(n):
        if np.isnan(z_vals[i]):
            continue

        if position == 0:
            if long_entry_vals[i]:
                position = 1
                bars_in_pos = 0
                long_entries.iloc[i] = True
            elif short_entry_vals[i]:
                position = -1
                bars_in_pos = 0
                short_entries.iloc[i] = True
        else:
            bars_in_pos += 1
            should_exit = exit_vals[i] or bars_in_pos >= hold_max
            if should_exit:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits