import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_min": (0.2, 2.5, "float"),
    "cierre_pos": (0.2, 0.8, "float"),
    "hold_dias": (0, 5, "int"),
    "cierre_gap_exit": (0, 1, "int"),
}


def _session_ids(index):
    return pd.Series(index.date, index=index)


def _daily_atr(df, atr_n):
    daily_high = df["high"].resample("1D").max()
    daily_low = df["low"].resample("1D").min()
    daily_close = df["close"].resample("1D").last()
    daily_high = daily_high.dropna()
    daily_low = daily_low.reindex(daily_high.index)
    daily_close = daily_close.reindex(daily_high.index)

    prev_close = daily_close.shift(1)
    tr = pd.concat([
        (daily_high - daily_low),
        (daily_high - prev_close).abs(),
        (daily_low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr, daily_close


def indicators(df, atr_n, gap_min, cierre_pos, hold_dias, cierre_gap_exit):
    session = _session_ids(df.index)
    is_first_bar = session != session.shift(1)

    atr_daily, prev_day_close_series = _daily_atr(df, atr_n)

    # Mapear ATR diario y cierre del dia previo a cada barra usando solo dias ya cerrados
    day_of_bar = pd.Series(df.index.normalize(), index=df.index)
    atr_lookup = atr_daily.reindex(day_of_bar.unique()).shift(1)
    prev_close_lookup = prev_day_close_series.reindex(day_of_bar.unique()).shift(1)

    atr_mapped = day_of_bar.map(atr_lookup)
    prev_close_mapped = day_of_bar.map(prev_close_lookup)

    gap = (df["open"] - prev_close_mapped)
    gap_norm = gap / atr_mapped.replace(0, np.nan)

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_bar = (df["close"] - df["low"]) / bar_range

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["atr_daily_mapped"] = atr_mapped
    out["prev_session_close"] = prev_close_mapped
    out["gap_norm"] = gap_norm
    out["close_pos_in_bar"] = close_pos_in_bar
    out["session_id"] = day_of_bar
    return out


def generate_signals(df, atr_n, gap_min, cierre_pos, hold_dias, cierre_gap_exit):
    ind = indicators(df, atr_n, gap_min, cierre_pos, hold_dias, cierre_gap_exit)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond = (
        ind["is_first_bar"]
        & (ind["gap_norm"] < -gap_min)
        & (ind["close_pos_in_bar"] >= cierre_pos)
    )
    entries = entry_cond.fillna(False)

    session_id = ind["session_id"]
    session_last_bar = session_id != session_id.shift(-1)

    prev_close_reached = df["close"] >= ind["prev_session_close"]
    early_gap_exit = prev_close_reached.fillna(False) & (cierre_gap_exit >= 1)

    if hold_dias <= 0:
        exits = (session_last_bar | early_gap_exit) & (~entries)
    else:
        entry_idx = np.where(entries.values)[0]
        exit_flags = np.zeros(len(df), dtype=bool)
        unique_sessions = pd.Index(session_id.unique())
        for i in entry_idx:
            start_session_pos = unique_sessions.get_loc(session_id.iloc[i])
            target_session_pos = min(start_session_pos + hold_dias, len(unique_sessions) - 1)
            target_session = unique_sessions[target_session_pos]
            mask_target_session = (session_id == target_session).values
            candidate_positions = np.where(mask_target_session)[0]
            if len(candidate_positions) == 0:
                continue
            exit_pos_default = candidate_positions[-1]

            if cierre_gap_exit >= 1:
                early_mask = early_gap_exit.values
                for j in range(i + 1, exit_pos_default + 1):
                    if early_mask[j]:
                        exit_flags[j] = True
                        break
                else:
                    exit_flags[exit_pos_default] = True
            else:
                exit_flags[exit_pos_default] = True

        exits = pd.Series(exit_flags, index=df.index)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)
    return entries, exits