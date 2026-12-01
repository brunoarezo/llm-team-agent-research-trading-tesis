import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 220, "int"),
    "entry_z": (0.8, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "vol_q": (0.3, 0.95, "float"),
}


def indicators(df_a, df_b, z_len, entry_z, exit_z, vol_q):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean = spread.rolling(z_len, min_periods=z_len).mean()
    std = spread.rolling(z_len, min_periods=z_len).std(ddof=0)
    z = (spread - mean) / std.replace(0.0, np.nan)

    ret_b = log_b.diff()
    realized_var = ret_b.rolling(20, min_periods=20).var(ddof=0)

    # Empirical quantile of current realized variance within trailing 500 bars,
    # using only past and current values (expanding-safe, no lookahead).
    q_win = 500

    def _rolling_quantile_rank(s):
        n = len(s)
        out = np.full(n, np.nan)
        vals = s.values
        for i in range(n):
            if np.isnan(vals[i]):
                continue
            start = max(0, i - q_win + 1)
            window = vals[start:i + 1]
            window = window[~np.isnan(window)]
            if window.size < 20:
                continue
            out[i] = (window <= vals[i]).sum() / window.size
        return pd.Series(out, index=s.index)

    vol_quantile = _rolling_quantile_rank(realized_var)

    df = pd.DataFrame({
        "spread": spread,
        "mean": mean,
        "std": std,
        "z": z,
        "realized_var": realized_var,
        "vol_quantile": vol_quantile,
    }, index=idx)

    return df


def generate_signals(df_a, df_b, z_len, entry_z, exit_z, vol_q):
    ind = indicators(df_a, df_b, z_len, entry_z, exit_z, vol_q)

    z = ind["z"]
    vq = ind["vol_quantile"]

    valid = z.notna() & vq.notna()

    cheap_spread = (z <= -entry_z) & (vq >= vol_q) & valid
    expensive_spread = (z >= entry_z) & (vq >= vol_q) & valid

    exit_from_long = (z >= -exit_z) & valid
    exit_from_short = (z <= exit_z) & valid

    entries_long = cheap_spread & ~exit_from_long
    entries_short = expensive_spread & ~exit_from_short

    conflict = entries_long & entries_short
    entries_long = entries_long & ~conflict
    entries_short = entries_short & ~conflict

    exits_long = exit_from_long
    exits_short = exit_from_short

    entries_long = entries_long.fillna(False)
    exits_long = exits_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_short = exits_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short