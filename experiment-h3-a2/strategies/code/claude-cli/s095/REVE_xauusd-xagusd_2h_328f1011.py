import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_n": (5, 40, "int"),
    "norm_win": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _session_mask(index):
    # Ventana de solapamiento Londres-Nueva York, aprox 13:00-16:00 UTC.
    hours = index.hour
    return (hours >= 13) & (hours < 16)


def indicators(df_a, df_b, lookback_n, norm_win, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_g = log_a - log_a.shift(lookback_n)
    r_s = log_b - log_b.shift(lookback_n)

    spread = r_s - r_g

    mean_spread = spread.rolling(norm_win, min_periods=norm_win).mean()
    std_spread = spread.rolling(norm_win, min_periods=norm_win).std()

    z = (spread - mean_spread) / std_spread.replace(0.0, np.nan)

    in_session = _session_mask(df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["r_g"] = r_g
    out["r_s"] = r_s
    out["spread"] = spread
    out["mean_spread"] = mean_spread
    out["std_spread"] = std_spread
    out["z"] = z
    out["in_session"] = in_session

    return out


def generate_signals(df_a, df_b, lookback_n, norm_win, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback_n, norm_win, entry_z, exit_z, hold_max)
    z = ind["z"]
    in_session = ind["in_session"]

    n = len(df_a.index)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    session_vals = in_session.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        sess_i = bool(session_vals[i])
        valid = not np.isnan(zi)

        if position == 0:
            if valid and sess_i:
                if zi < -entry_z:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > entry_z:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = False
            if valid and abs(zi) < exit_z:
                should_exit = True
            elif bars_in_pos >= hold_max:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short