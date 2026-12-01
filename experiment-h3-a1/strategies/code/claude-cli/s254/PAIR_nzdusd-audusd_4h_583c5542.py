import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (12, 60, "int"),
    "z_win": (30, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (6, 60, "int"),
    "vol_pct_min": (20.0, 60.0, "float"),
}


def _build(df_a, df_b, lookback, z_win, z_entry, hold_max, vol_pct_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(lookback)
    r_b = log_b - log_b.shift(lookback)

    d = r_a - r_b

    mean_d = d.rolling(z_win).mean()
    std_d = d.rolling(z_win).std()

    z = (d - mean_d) / std_d
    z = z.replace([np.inf, -np.inf], np.nan)

    vol_rank = std_d.rolling(300).apply(
        lambda w: (w[-1] > w[:-1]).mean() * 100.0 if len(w) > 1 else np.nan,
        raw=True,
    )

    return d, mean_d, std_d, z, vol_rank


def indicators(df_a, df_b, lookback, z_win, z_entry, hold_max, vol_pct_min):
    d, mean_d, std_d, z, vol_rank = _build(
        df_a, df_b, lookback, z_win, z_entry, hold_max, vol_pct_min
    )
    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(lookback)
    out["r_b"] = np.log(df_b["close"]) - np.log(df_b["close"]).shift(lookback)
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, lookback, z_win, z_entry, hold_max, vol_pct_min):
    d, mean_d, std_d, z, vol_rank = _build(
        df_a, df_b, lookback, z_win, z_entry, hold_max, vol_pct_min
    )

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_rank.to_numpy()

    vol_ok = vol_vals > vol_pct_min

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_ok[i] if not np.isnan(vol_vals[i]) else False

        if np.isnan(zi):
            continue

        if position == 0:
            if vi and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= 0 or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= 0 or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short