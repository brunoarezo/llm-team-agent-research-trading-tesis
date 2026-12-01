import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (60, 500, "int"),
    "lookback_fast": (2, 24, "int"),
    "delta_z": (0.3, 2.0, "float"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
}


def indicators(df_a, df_b, n_slow, lookback_fast, delta_z, entry_z, exit_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    mean_spread = spread.rolling(window=n_slow, min_periods=n_slow).mean()
    std_spread = spread.rolling(window=n_slow, min_periods=n_slow).std()
    zscore = (spread - mean_spread) / std_spread
    z_delta_fast = zscore - zscore.shift(lookback_fast)

    hour = pd.Series(df_a.index.hour, index=df_a.index)
    in_session = (hour >= 13) & (hour < 20)

    stop_z = entry_z * 1.75

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean_spread": mean_spread,
            "std_spread": std_spread,
            "zscore": zscore,
            "z_delta_fast": z_delta_fast,
            "in_session": in_session,
            "stop_z": stop_z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_slow, lookback_fast, delta_z, entry_z, exit_z):
    ind = indicators(df_a, df_b, n_slow, lookback_fast, delta_z, entry_z, exit_z)
    z = ind["zscore"]
    z_delta = ind["z_delta_fast"]
    in_session = ind["in_session"]
    stop_z = entry_z * 1.75
    max_bars = 240

    raw_long_entry = (z > entry_z) & (z_delta > delta_z) & in_session
    raw_short_entry = (z < -entry_z) & (z_delta < -delta_z) & in_session

    entradas_largo = (raw_long_entry & ~raw_short_entry).fillna(False)
    entradas_corto = (raw_short_entry & ~raw_long_entry).fillna(False)

    converged = z.abs() < exit_z
    thesis_break = z.abs() > stop_z

    def bars_since_entry(entry_bool):
        pos = pd.Series(np.arange(len(df_a.index)), index=df_a.index, dtype=float)
        entry_pos = pos.where(entry_bool)
        last_entry_pos = entry_pos.ffill()
        elapsed = pos - last_entry_pos
        return elapsed

    elapsed_long = bars_since_entry(entradas_largo)
    elapsed_short = bars_since_entry(entradas_corto)

    time_stop_long = elapsed_long >= max_bars
    time_stop_short = elapsed_short >= max_bars

    salidas_largo = ((converged | thesis_break | time_stop_long) & z.notna()).fillna(False)
    salidas_corto = ((converged | thesis_break | time_stop_short) & z.notna()).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto