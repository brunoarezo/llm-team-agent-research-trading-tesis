import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
}


def _session_masks(index):
    session_start = pd.Timestamp("09:30").time()
    session_end = pd.Timestamp("16:00").time()
    last_bar_time = pd.Timestamp("15:30").time()

    idx_time = index.time
    is_session = pd.Series(
        (idx_time >= session_start) & (idx_time < session_end), index=index
    )
    force_exit_bar = pd.Series(idx_time == last_bar_time, index=index)
    return is_session, force_exit_bar


def indicators(df_a, df_b, ventana, entry_z, exit_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std

    is_session, force_exit_bar = _session_masks(df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["is_session"] = is_session
    out["force_exit_bar"] = force_exit_bar
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z)

    z = ind["zscore"].to_numpy()
    is_session = ind["is_session"].to_numpy()
    force_exit_bar = ind["force_exit_bar"].to_numpy()
    n = len(z)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread (long A / short B), -1 = corto el spread

    for i in range(n):
        zi = z[i]
        must_close = bool(force_exit_bar[i]) or (not bool(is_session[i]))

        if np.isnan(zi):
            if position == 1 and must_close:
                exits_long[i] = True
                position = 0
            elif position == -1 and must_close:
                exits_short[i] = True
                position = 0
            continue

        cheap = zi < -entry_z
        expensive = zi > entry_z
        reverted = abs(zi) < exit_z

        if position == 0:
            if bool(is_session[i]) and not bool(force_exit_bar[i]) and cheap:
                entries_long[i] = True
                position = 1
            elif bool(is_session[i]) and not bool(force_exit_bar[i]) and expensive:
                entries_short[i] = True
                position = -1
        elif position == 1:
            if reverted or must_close:
                exits_long[i] = True
                position = 0
        elif position == -1:
            if reverted or must_close:
                exits_short[i] = True
                position = 0

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )