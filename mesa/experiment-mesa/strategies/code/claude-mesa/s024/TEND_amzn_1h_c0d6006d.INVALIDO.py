import pandas as pd
import numpy as np

PARAM_SPACE = {
    "v_frac": (0.6, 1.4, "float"),
    "g_atr": (0.1, 1.5, "float"),
    "atr_n": (20, 240, "int"),
    "vol_n": (10, 80, "int"),
}


def _session_date(idx):
    return pd.Series(idx.date, index=idx)


def indicators(df, v_frac, g_atr, atr_n, vol_n):
    idx = df.index
    hour = idx.hour
    sess = _session_date(idx)

    atr = (df["high"] - df["low"]).rolling(atr_n, min_periods=atr_n).mean()

    is_h19 = hour == 19
    is_h16 = hour == 16

    vol_h19 = df["volume"].where(is_h19)
    vol_h19_ffill_count = vol_h19.copy()

    # Median of volume at hour-19 bars over the last vol_n such sessions,
    # excluding the current one. Build a series only defined on hour-19 bars,
    # then take a rolling median shifted by one bar (that bar itself excluded).
    vol_h19_series = df["volume"].where(is_h19)
    vol_h19_values = vol_h19_series.dropna()
    med_on_h19 = vol_h19_values.shift(1).rolling(vol_n, min_periods=vol_n).median()
    vol_med_h19 = pd.Series(np.nan, index=idx)
    vol_med_h19.loc[med_on_h19.index] = med_on_h19.values

    close_h16 = df["close"].where(is_h16)
    close_h16_by_session = close_h16.groupby(sess).transform(
        lambda s: s.ffill().bfill() if False else s
    )
    # Map each session's hour-16 close onto all bars of that session,
    # using only values known up to and including that bar (no lookahead):
    # for the hour-19 bar itself, hour-16 of the same session already happened earlier that day.
    close_h16_vals = df["close"].where(is_h16)
    close_h16_per_session = close_h16_vals.groupby(sess).ffill()

    has_h16 = is_h16.groupby(sess).transform("any")
    has_h19 = is_h19.groupby(sess).transform("any")

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["vol_h19"] = vol_h19_series
    out["vol_med_h19"] = vol_med_h19
    out["close_h16_mapped"] = close_h16_per_session
    out["has_h16"] = has_h16
    out["has_h19"] = has_h19
    out["morning_advance"] = df["close"] - close_h16_per_session
    return out


def generate_signals(df, v_frac, g_atr, atr_n, vol_n):
    idx = df.index
    hour = idx.hour
    sess = _session_date(idx)

    ind = indicators(df, v_frac, g_atr, atr_n, vol_n)

    is_h19 = hour == 19
    is_h22 = hour == 22

    cond_valley = ind["vol_h19"] <= (v_frac * ind["vol_med_h19"])
    cond_advance = ind["morning_advance"] >= (g_atr * ind["atr"])

    entry_candidate = (
        is_h19
        & ind["has_h16"].astype(bool)
        & ind["has_h19"].astype(bool)
        & cond_valley.fillna(False)
        & cond_advance.fillna(False)
        & ind["vol_med_h19"].notna()
        & ind["atr"].notna()
        & ind["close_h16_mapped"].notna()
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    # At most one entry per session: keep only the first hour-19 bar per session
    # that satisfies the condition (there's only ever one hour-19 bar per session anyway,
    # but this also guards against duplicated timestamps).
    entry_candidate_df = pd.DataFrame({"flag": entry_candidate, "sess": sess})
    first_true_mask = (
        entry_candidate_df.groupby("sess")["flag"]
        .transform(lambda s: s & (s.cumsum() == 1))
    )
    entries = first_true_mask.reindex(idx).fillna(False).astype(bool)

    # No overlapping positions: suppress an entry if a previous position
    # (within the same or later processed order) hasn't exited yet.
    # Exit is 3 bars later (hour 22) or last available bar with hour>=21 that session.
    n = len(idx)
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)
    sess_arr = sess.to_numpy()
    hour_arr = hour.to_numpy()

    in_position_until = -1  # positional index up to which (inclusive) we are in a position

    final_entries = np.zeros(n, dtype=bool)

    for i in range(n):
        if not entries_arr[i]:
            continue
        if i <= in_position_until:
            continue
        # find exit bar: same session, hour 22, after i; else last bar same session with hour>=21
        cur_sess = sess_arr[i]
        exit_i = -1
        preferred_i = -1
        fallback_i = -1
        j = i + 1
        while j < n and sess_arr[j] == cur_sess:
            if hour_arr[j] == 22:
                preferred_i = j
                break
            if hour_arr[j] >= 21:
                fallback_i = j
            j += 1
        if preferred_i != -1:
            exit_i = preferred_i
        elif fallback_i != -1:
            exit_i = fallback_i

        if exit_i == -1:
            # no valid exit bar available in this session after entry -> skip this entry
            continue

        final_entries[i] = True
        exits_arr[exit_i] = True
        in_position_until = exit_i

    entries = pd.Series(final_entries, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits