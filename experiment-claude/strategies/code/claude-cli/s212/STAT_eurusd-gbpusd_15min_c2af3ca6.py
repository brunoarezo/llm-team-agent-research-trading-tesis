import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_win": (10, 80, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (4, 40, "int"),
}

HOUR_START = 13
HOUR_END = 17


def indicators(df_a, df_b, ma_win, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_ma = spread.rolling(ma_win, min_periods=ma_win).mean()
    spread_std = spread.rolling(ma_win, min_periods=ma_win).std()

    resid = spread - spread_ma
    z = resid / spread_std.replace(0.0, np.nan)

    hour = pd.Series(spread.index.hour, index=spread.index)
    in_session = (hour >= HOUR_START) & (hour < HOUR_END)
    at_session_end = hour == (HOUR_END - 1)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_ma"] = spread_ma
    out["spread_std"] = spread_std
    out["resid"] = resid
    out["z"] = z
    out["in_session"] = in_session
    out["at_session_end"] = at_session_end

    return out


def generate_signals(df_a, df_b, ma_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ma_win, z_in, z_out, hold_max)
    z = ind["z"]
    in_session = ind["in_session"]
    at_session_end = ind["at_session_end"]

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    in_sess_vals = in_session.to_numpy()
    at_end_vals = at_session_end.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    ent_long = np.zeros(n, dtype=bool)
    ex_long = np.zeros(n, dtype=bool)
    ent_short = np.zeros(n, dtype=bool)
    ex_short = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)
        session_i = bool(in_sess_vals[i])
        end_i = bool(at_end_vals[i])

        if position != 0:
            bars_in_pos += 1
            should_exit = False

            if valid and abs(zi) < z_out:
                should_exit = True
            if bars_in_pos >= hold_max:
                should_exit = True
            if not session_i or end_i:
                should_exit = True

            if should_exit:
                if position == 1:
                    ex_long[i] = True
                else:
                    ex_short[i] = True
                position = 0
                bars_in_pos = 0
                continue

        if position == 0 and valid and session_i and not end_i:
            if zi < -z_in:
                ent_long[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                ent_short[i] = True
                position = -1
                bars_in_pos = 0

    entries_long[:] = ent_long
    exits_long[:] = ex_long
    entries_short[:] = ent_short
    exits_short[:] = ex_short

    return entries_long, exits_long, entries_short, exits_short