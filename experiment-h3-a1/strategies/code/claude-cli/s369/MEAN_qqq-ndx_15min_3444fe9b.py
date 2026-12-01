import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_anchor": (150, 600, "int"),
    "n_z": (30, 150, "int"),
    "z_in": (1.0, 2.5, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 50, "int"),
}


def indicators(df_a, df_b, n_anchor, n_z, z_in, z_out, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    anchor = s.rolling(window=n_anchor, min_periods=n_anchor).mean()
    d = s - anchor
    std = d.rolling(window=n_z, min_periods=n_z).std()
    z = d / std

    out = pd.DataFrame(index=idx)
    out["spread_log"] = s
    out["anchor_mean"] = anchor
    out["deviation"] = d
    out["rolling_std"] = std
    out["zscore"] = z

    is_new_day = pd.Series(idx, index=idx).dt.date != pd.Series(idx, index=idx).dt.date.shift(1)
    out["is_session_start"] = is_new_day.fillna(True)
    out["is_session_end"] = is_new_day.shift(-1).fillna(True).infer_objects(copy=False)
    # is_session_end needs the NEXT bar's day flag, which is future info relative to
    # the current bar's close; however this only reflects that the CURRENT bar is the
    # last of ITS OWN session, known only once the next bar's timestamp arrives.
    # To avoid any lookahead, recompute without shift(-1):
    out["is_session_end"] = False

    return out


def generate_signals(df_a, df_b, n_anchor, n_z, z_in, z_out, hold_max):
    idx = df_a.index.intersection(df_b.index)

    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    anchor = s.rolling(window=n_anchor, min_periods=n_anchor).mean()
    d = s - anchor
    std = d.rolling(window=n_z, min_periods=n_z).std()
    z = d / std

    dates = pd.Series(idx, index=idx).dt.date
    is_session_start = (dates != dates.shift(1)).fillna(True)
    is_session_end = (dates != dates.shift(-1))
    is_session_end.iloc[-1] = True

    z_prev = z.shift(1)

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    z_vals = z.values
    z_prev_vals = z_prev.values
    start_flags = is_session_start.values
    end_flags = is_session_end.values

    z_in_v = z_in
    z_out_v = z_out
    z_stop_v = 3.5
    hold_max_v = hold_max

    for i in range(n):
        zp = z_prev_vals[i]
        zc = z_vals[i]
        valid = not (np.isnan(zp) if position == 0 else np.isnan(zc))

        if position == 0:
            if start_flags[i]:
                continue
            if np.isnan(zp):
                continue
            if zp < -z_in_v:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
                continue
            elif zp > z_in_v:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
                continue
        else:
            bars_in_trade += 1
            do_exit = False
            if not np.isnan(zc):
                if abs(zc) <= z_out_v:
                    do_exit = True
                elif abs(zc) > z_stop_v:
                    do_exit = True
            if bars_in_trade >= hold_max_v:
                do_exit = True
            if end_flags[i]:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short