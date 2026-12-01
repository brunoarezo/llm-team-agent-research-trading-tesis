import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "beta_win": (20, 120, "int"),
    "lookback": (30, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _overlap_mask(index):
    # Ventana de solape entre sesión europea y americana (hora UTC de la barra).
    # Aproximación: 13:30-16:00 UTC cubre la apertura US con Europa aún líquida.
    hours = index.hour + index.minute / 60.0
    return (hours >= 13.5) & (hours < 16.0)


def _beta_series(df_a, df_b, beta_win):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()
    std_a = ret_a.rolling(beta_win, min_periods=beta_win).std()
    std_b = ret_b.rolling(beta_win, min_periods=beta_win).std()
    beta = std_a / std_b.replace(0.0, np.nan)
    return beta


def indicators(df_a, df_b, beta_win, lookback, z_entry, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    beta = _beta_series(df_a.reindex(idx), df_b.reindex(idx), beta_win)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - beta * log_b

    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std()
    zscore = (spread - mean) / std.replace(0.0, np.nan)

    in_overlap = pd.Series(_overlap_mask(idx), index=idx)

    out = pd.DataFrame(index=idx)
    out["beta"] = beta
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    out["in_overlap"] = in_overlap

    return out


def generate_signals(df_a, df_b, beta_win, lookback, z_entry, hold_max):
    ind = indicators(df_a, df_b, beta_win, lookback, z_entry, hold_max)
    idx = ind.index

    z = ind["zscore"]
    in_overlap = ind["in_overlap"].fillna(False)

    valid = z.notna() & in_overlap

    long_entries = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    valid_vals = valid.values
    n = len(idx)

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if position == 0:
            if vi:
                if zi < -z_entry:
                    long_entries.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    short_entries.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            crossed_zero = False
            if vi and not math.isnan(zi):
                if position == 1 and zi >= 0:
                    crossed_zero = True
                elif position == -1 and zi <= 0:
                    crossed_zero = True

            timed_out = bars_in_pos >= hold_max

            if crossed_zero or timed_out:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits