import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_z": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_move": (0.3, 2.5, "float"),
    "hold_max": (5, 80, "int"),
}


def _residual(df_a, df_b):
    # A = usdcad, B = audusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    return log_a + log_b


def indicators(df_a, df_b, lookback_z, entry_z, exit_z, min_move, hold_max):
    residual = _residual(df_a, df_b)

    mean = residual.rolling(lookback_z, min_periods=lookback_z).mean()
    std = residual.rolling(lookback_z, min_periods=lookback_z).std()
    z = (residual - mean) / std.replace(0.0, np.nan)

    # Movimiento en desviaciones estándar durante las últimas 8 barras
    move_raw = (residual - residual.shift(8)).abs()
    move_in_std = move_raw / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["residual"] = residual
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    out["move_in_std"] = move_in_std
    return out


def generate_signals(df_a, df_b, lookback_z, entry_z, exit_z, min_move, hold_max):
    ind = indicators(df_a, df_b, lookback_z, entry_z, exit_z, min_move, hold_max)
    z = ind["zscore"]
    move = ind["move_in_std"]

    valid = z.notna() & move.notna()

    cheap = valid & (z < -entry_z) & (move >= min_move)
    expensive = valid & (z > entry_z) & (move >= min_move)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    valid_vals = valid.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]

        if position == 0:
            if cheap_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short