import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "w_scale": (30, 180, "int"),
    "n_sesiones": (2, 8, "int"),
}


def _session_ids(df):
    dates = pd.Index(df.index.date)
    codes, _ = pd.factorize(dates)
    return codes


def indicators(df, w_scale, n_sesiones):
    close = df["close"]
    open_ = df["open"]
    hour = df.index.hour

    log_close = np.log(close)
    logret = log_close.diff()
    abs_logret = logret.abs()

    # s en la barra t: media de |logret| sobre w_scale barras cuyo cierre
    # es estrictamente anterior a t (se excluye logret_t vía el shift(1)).
    s = abs_logret.shift(1).rolling(w_scale, min_periods=w_scale).mean()

    r = np.log(close / open_)
    z = r / s

    mask16 = hour == 16
    cond_val = (r >= 1.2 * s) & s.notna()
    cond16_full = pd.Series(False, index=df.index)
    cond16_full.loc[mask16] = cond_val.loc[mask16]

    idx16 = df.index[mask16]
    cond16_vals = cond16_full.loc[idx16]
    prev_cond16 = cond16_vals.shift(1)
    entry_signal_16 = cond16_vals & (prev_cond16 == False)

    signal16 = pd.Series(False, index=df.index)
    signal16.loc[idx16] = entry_signal_16

    session_id = pd.Series(_session_ids(df), index=df.index)
    stop_level = -4.0 * s
    n_ses_col = pd.Series(float(n_sesiones), index=df.index)

    out = pd.DataFrame(
        {
            "r": r,
            "s": s,
            "z": z,
            "hour": hour,
            "cond16": cond16_full,
            "signal16": signal16,
            "session_id": session_id,
            "stop_level": stop_level,
            "n_sesiones": n_ses_col,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_scale, n_sesiones):
    close = df["close"]
    open_ = df["open"]
    hour = df.index.hour

    log_close = np.log(close)
    logret = log_close.diff()
    abs_logret = logret.abs()
    s = abs_logret.shift(1).rolling(w_scale, min_periods=w_scale).mean()
    r = np.log(close / open_)

    mask16 = hour == 16
    cond_val = (r >= 1.2 * s) & s.notna()
    cond16_full = pd.Series(False, index=df.index)
    cond16_full.loc[mask16] = cond_val.loc[mask16]

    idx16 = df.index[mask16]
    cond16_vals = cond16_full.loc[idx16]
    prev_cond16 = cond16_vals.shift(1)
    entry_signal_16 = cond16_vals & (prev_cond16 == False)

    signal16 = pd.Series(False, index=df.index)
    signal16.loc[idx16] = entry_signal_16

    # Ejecución fija en la apertura de la barra siguiente (16:00 -> 18:00).
    entries_candidate = signal16.shift(1, fill_value=False)

    open_a = open_.values
    close_a = close.values
    hour_a = hour.values
    s_a = s.values
    cand = entries_candidate.values
    session_id = _session_ids(df)

    n = len(df)
    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    s_entry = np.nan
    open_entry = np.nan
    target_min_session = -1

    for t in range(n):
        if in_position:
            if pending_exit:
                # Barra de 00:00 bloqueó la ejecución: se liquida ahora.
                final_exits[t] = True
                in_position = False
                pending_exit = False
                continue

            stop_hit = (not np.isnan(s_entry)) and (
                np.log(close_a[t] / open_entry) <= -4.0 * s_entry
            )
            time_hit = (hour_a[t] == 22) and (session_id[t] >= target_min_session)

            if stop_hit or time_hit:
                if hour_a[t] == 0:
                    pending_exit = True
                else:
                    final_exits[t] = True
                    in_position = False
        else:
            if t >= 1 and cand[t]:
                s_e = s_a[t - 1]
                if not np.isnan(s_e):
                    cancel = np.log(close_a[t] / open_a[t]) <= -4.0 * s_e
                    if not cancel:
                        in_position = True
                        open_entry = open_a[t]
                        s_entry = s_e
                        final_entries[t] = True
                        target_min_session = session_id[t] + n_sesiones

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)
    return entries, exits