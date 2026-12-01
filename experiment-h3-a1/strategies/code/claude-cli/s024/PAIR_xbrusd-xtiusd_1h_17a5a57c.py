import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_norm": (10, 80, "int"),
    "n_z": (100, 800, "int"),
    "z_ent": (1.0, 3.0, "float"),
    "z_sal": (0.1, 1.2, "float"),
    "hold_bars": (10, 150, "int"),
}


def indicators(df_a, df_b, n_norm, n_z, z_ent, z_sal, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_cum_a = log_a - log_a.shift(n_norm)
    ret_cum_b = log_b - log_b.shift(n_norm)

    spread = ret_cum_a - ret_cum_b

    mean_z = spread.rolling(window=n_z, min_periods=n_z).mean()
    std_z = spread.rolling(window=n_z, min_periods=n_z).std()
    zscore = (spread - mean_z) / std_z

    ret_b_1 = log_b.diff()
    realized_vol_b = ret_b_1.rolling(window=n_norm, min_periods=n_norm).std()
    vol_median = realized_vol_b.rolling(window=500, min_periods=500).median()
    regime_active = realized_vol_b > vol_median

    out = pd.DataFrame(index=df_a.index)
    out["ret_cum_a"] = ret_cum_a
    out["ret_cum_b"] = ret_cum_b
    out["spread"] = spread
    out["mean_z"] = mean_z
    out["std_z"] = std_z
    out["zscore"] = zscore
    out["realized_vol_b"] = realized_vol_b
    out["vol_median"] = vol_median
    out["regime_active"] = regime_active
    return out


def generate_signals(df_a, df_b, n_norm, n_z, z_ent, z_sal, hold_bars):
    ind = indicators(df_a, df_b, n_norm, n_z, z_ent, z_sal, hold_bars)
    z = ind["zscore"]
    regime = ind["regime_active"].fillna(False)

    valid = z.notna()

    raw_entry_long = (z < -z_ent) & regime & valid
    raw_entry_short = (z > z_ent) & regime & valid

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    raw_el = raw_entry_long.values
    raw_es = raw_entry_short.values
    valid_vals = valid.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es_ = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_el[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif raw_es[i]:
                position = -1
                bars_in_pos = 0
                es_[i] = True
        elif position == 1:
            bars_in_pos += 1
            zc = z_vals[i] if valid_vals[i] else np.nan
            close_cond = (not np.isnan(zc) and abs(zc) < z_sal) or (bars_in_pos >= hold_bars)
            if close_cond:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            zc = z_vals[i] if valid_vals[i] else np.nan
            close_cond = (not np.isnan(zc) and abs(zc) < z_sal) or (bars_in_pos >= hold_bars)
            if close_cond:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es_, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short