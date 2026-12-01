import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.2, 1.2, "float"),
    "vent_vol": (10, 60, "int"),
    "ratio_act": (0.5, 1.8, "float"),
    "hold_bars": (1, 6, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_min, vent_vol, ratio_act, hold_bars):
    sess = _session_id(df.index)

    is_first_bar = sess != sess.shift(1)
    is_first_bar.iloc[0] = True

    prev_session_close = df["close"].where(is_first_bar.shift(1).fillna(False).astype(bool))
    prev_session_close = prev_session_close.reindex(df.index).ffill()
    prev_close_for_gap = prev_session_close.shift(1)
    prev_close_for_gap = prev_close_for_gap.where(is_first_bar)

    daily_close = df["close"].groupby(sess).last()
    daily_ret = daily_close.pct_change()
    ret_vol = daily_ret.rolling(vent_vol, min_periods=max(5, vent_vol // 2)).std()
    ret_vol_shifted = ret_vol.shift(1)
    vol_for_session = sess.map(ret_vol_shifted)

    gap = (prev_close_for_gap - df["open"]) / prev_close_for_gap
    gap_threshold_value = gap_min * vol_for_session

    first_bar_volume = df["volume"].where(is_first_bar)
    first_bar_vol_by_session = first_bar_volume.groupby(sess).first()
    avg_first_bar_volume = first_bar_vol_by_session.rolling(
        vent_vol, min_periods=max(5, vent_vol // 2)
    ).mean()
    avg_first_bar_volume_shifted = avg_first_bar_volume.shift(1)
    avg_act_for_session = sess.map(avg_first_bar_volume_shifted)

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / bar_range
    close_position = close_position.fillna(0.5)

    bar_idx_in_session = pd.Series(range(len(df)), index=df.index).groupby(sess).cumcount()

    out = pd.DataFrame(index=df.index)
    out["session_id"] = sess
    out["is_first_bar"] = is_first_bar
    out["bar_idx_in_session"] = bar_idx_in_session
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold_value
    out["close_position"] = close_position
    out["first_bar_volume"] = first_bar_volume
    out["avg_first_bar_volume"] = avg_act_for_session
    out["volume_ratio"] = df["volume"] / avg_act_for_session
    out["no_follow_through"] = (df["close"] >= df["open"]) | (close_position >= (2.0 / 3.0))
    out["activity_exhausted"] = out["volume_ratio"] < ratio_act
    out["gap_down_relevant"] = gap >= gap_threshold_value

    return out


def generate_signals(df, gap_min, vent_vol, ratio_act, hold_bars):
    ind = indicators(df, gap_min, vent_vol, ratio_act, hold_bars)
    sess = ind["session_id"]

    entry_condition = (
        ind["is_first_bar"]
        & ind["gap_down_relevant"]
        & ind["no_follow_through"]
        & ind["activity_exhausted"]
        & ind["gap_threshold"].notna()
        & ind["avg_first_bar_volume"].notna()
        & ind["gap"].notna()
    )

    entries = entry_condition.fillna(False)

    is_last_bar = sess != sess.shift(-1)
    is_last_bar.iloc[-1] = True

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    sess_values = sess.to_numpy()
    last_bar_values = is_last_bar.to_numpy()

    for pos in entry_positions:
        current_sess = sess_values[pos]
        target_pos = pos + hold_bars
        exit_pos = None
        for p in range(pos + 1, min(target_pos, n - 1) + 1):
            if p >= n or sess_values[p] != current_sess:
                break
            if last_bar_values[p]:
                exit_pos = p
                break
            if p == target_pos:
                exit_pos = p
                break
        if exit_pos is None:
            for p in range(pos + 1, n):
                if sess_values[p] != current_sess:
                    exit_pos = p - 1
                    break
                if last_bar_values[p]:
                    exit_pos = p
                    break
            if exit_pos is None:
                exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits