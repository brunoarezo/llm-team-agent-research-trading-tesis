import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "shock_mult": (2.0, 8.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, shock_mult, atr_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean = spread.rolling(z_window, min_periods=z_window).mean()
    std = spread.rolling(z_window, min_periods=z_window).std(ddof=0)
    z = (spread - mean) / std.replace(0.0, np.nan)

    ret_a = close_a.pct_change().abs()
    ret_b = close_b.pct_change().abs()

    high_a, low_a, prev_close_a = df_a["high"], df_a["low"], close_a.shift(1)
    tr_a = pd.concat(
        [
            (high_a - low_a),
            (high_a - prev_close_a).abs(),
            (low_a - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_a = tr_a.rolling(atr_n, min_periods=atr_n).mean()

    high_b, low_b, prev_close_b = df_b["high"], df_b["low"], close_b.shift(1)
    tr_b = pd.concat(
        [
            (high_b - low_b),
            (high_b - prev_close_b).abs(),
            (low_b - prev_close_b).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_b = tr_b.rolling(atr_n, min_periods=atr_n).mean()

    atr_pct_a = atr_a / prev_close_a
    atr_pct_b = atr_b / prev_close_b

    # Shock si la pata que más se movió excede shock_mult veces su ATR% propio
    shock_a = ret_a > (shock_mult * atr_pct_a)
    shock_b = ret_b > (shock_mult * atr_pct_b)
    is_shock = (shock_a | shock_b).fillna(False)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["atr_pct_a"] = atr_pct_a
    out["atr_pct_b"] = atr_pct_b
    out["is_shock"] = is_shock
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, shock_mult, atr_n):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, shock_mult, atr_n)
    z = ind["z"]
    is_shock = ind["is_shock"]

    valid = z.notna()
    no_shock = (~is_shock) & valid

    long_entries = (z < -z_entry) & no_shock
    short_entries = (z > z_entry) & no_shock

    exit_cond = (z.abs() < z_exit) & valid

    long_exits = exit_cond.copy()
    short_exits = exit_cond.copy()

    long_entries = long_entries.fillna(False)
    short_entries = short_entries.fillna(False)
    long_exits = long_exits.fillna(False)
    short_exits = short_exits.fillna(False)

    # Exclusividad estricta entre entrada largo y entrada corto (no debería
    # solaparse por construcción, pero se fuerza por seguridad).
    overlap = long_entries & short_entries
    if overlap.any():
        long_entries = long_entries & ~overlap
        short_entries = short_entries & ~overlap

    return long_entries, long_exits, short_entries, short_exits