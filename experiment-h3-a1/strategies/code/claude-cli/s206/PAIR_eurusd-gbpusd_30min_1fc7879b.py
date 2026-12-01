import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "vol_min_k": (0.5, 2.5, "float"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_min_k):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / sigma

    ventana_vol = ventana * 5
    vol_median = sigma.rolling(window=ventana_vol, min_periods=ventana_vol).median()
    vol_ratio = sigma / vol_median

    entry_margin_long = (-zscore) - z_in
    entry_margin_short = zscore - z_in
    exit_margin = z_out - zscore.abs()
    vol_margin = vol_ratio - vol_min_k

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "zscore": zscore,
            "vol_median": vol_median,
            "vol_ratio": vol_ratio,
            "entry_margin_long": entry_margin_long,
            "entry_margin_short": entry_margin_short,
            "exit_margin": exit_margin,
            "vol_margin": vol_margin,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max, vol_min_k):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_min_k)
    idx = ind.index
    n = len(idx)

    zscore = ind["zscore"]
    vol_margin = ind["vol_margin"]

    entries_long = [False] * n
    exits_long = [False] * n
    entries_short = [False] * n
    exits_short = [False] * n

    position = 0
    bars_in_pos = 0

    for i in range(n):
        z_val = zscore.iloc[i]
        vol_val = vol_margin.iloc[i]

        if position == 0:
            if pd.isna(z_val) or pd.isna(vol_val):
                continue
            vol_ok = vol_val > 0.0
            if vol_ok and z_val < -z_in:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok and z_val > z_in:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if pd.isna(z_val):
                should_exit = bars_in_pos >= hold_max
            else:
                should_exit = (abs(z_val) < z_out) or (bars_in_pos >= hold_max)

            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long_s = pd.Series(entries_long, index=idx, dtype=bool)
    exits_long_s = pd.Series(exits_long, index=idx, dtype=bool)
    entries_short_s = pd.Series(entries_short, index=idx, dtype=bool)
    exits_short_s = pd.Series(exits_short, index=idx, dtype=bool)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s