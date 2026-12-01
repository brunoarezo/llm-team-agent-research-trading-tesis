import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "vol_pctl": (0.80, 0.98, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, ma_window, z_entry, z_exit, hold_max, vol_pctl):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_ma = spread.rolling(ma_window, min_periods=ma_window).mean()
    spread_std = spread.rolling(ma_window, min_periods=ma_window).std()

    demeaned = spread - spread_ma
    z = demeaned / spread_std.replace(0, np.nan)

    tr_a = _true_range(df_a)
    tr_b = _true_range(df_b)
    atr_a = tr_a.rolling(ma_window, min_periods=ma_window).mean()
    atr_b = tr_b.rolling(ma_window, min_periods=ma_window).mean()
    combined_range = (atr_a + atr_b) / 2.0

    # Percentil expandido de la propia historia de combined_range, sin mirar al futuro.
    range_rank = combined_range.expanding(min_periods=ma_window).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_ma": spread_ma,
            "spread_std": spread_std,
            "z": z,
            "combined_range": combined_range,
            "range_rank": range_rank,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ma_window, z_entry, z_exit, hold_max, vol_pctl):
    ind = indicators(df_a, df_b, ma_window, z_entry, z_exit, hold_max, vol_pctl)
    z = ind["z"]
    range_rank = ind["range_rank"]

    valid = z.notna() & range_rank.notna()
    calm_regime = range_rank < vol_pctl

    raw_long_entry = (z < -z_entry) & calm_regime & valid
    raw_short_entry = (z > z_entry) & calm_regime & valid
    raw_exit_signal = (z.abs() < z_exit) & valid

    n = len(ind)
    idx = ind.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    raw_long_entry_v = raw_long_entry.values
    raw_short_entry_v = raw_short_entry.values
    raw_exit_v = raw_exit_signal.values

    for i in range(n):
        if position == 0:
            if raw_long_entry_v[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry_v[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if raw_exit_v[i] or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if raw_exit_v[i] or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short