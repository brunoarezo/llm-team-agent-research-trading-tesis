import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (2, 8, "int"),
    "buffer_atr": (0.05, 1.0, "float"),
    "tick_mult": (0.8, 2.5, "float"),
    "hold_bars": (4, 30, "int"),
    "atr_period": (10, 30, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, or_bars, buffer_atr, tick_mult, hold_bars, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    sess = _session_id(df.index)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    vol_avg40 = volume.rolling(40, min_periods=40).mean()

    bar_in_session = sess.groupby(sess).cumcount()
    bar_in_session.index = df.index

    or_high = pd.Series(index=df.index, dtype=float)
    or_low = pd.Series(index=df.index, dtype=float)

    for _, idx in sess.groupby(sess).groups.items():
        n = len(idx)
        if n == 0:
            continue
        take = min(or_bars, n)
        rng_high = high.loc[idx].iloc[:take].max()
        rng_low = low.loc[idx].iloc[:take].min()
        pos = bar_in_session.loc[idx]
        valid_mask = pos.loc[idx] >= or_bars
        or_high.loc[idx[valid_mask.values]] = rng_high
        or_low.loc[idx[valid_mask.values]] = rng_low

    breakout_level = or_high + buffer_atr * atr
    tick_ratio = volume / vol_avg40

    out = pd.DataFrame(
        {
            "atr": atr,
            "or_high": or_high,
            "or_low": or_low,
            "breakout_level": breakout_level,
            "vol_avg40": vol_avg40,
            "tick_ratio": tick_ratio,
            "bar_in_session": bar_in_session,
        },
        index=df.index,
    )
    return out


def generate_signals(df, or_bars, buffer_atr, tick_mult, hold_bars, atr_period):
    ind = indicators(df, or_bars, buffer_atr, tick_mult, hold_bars, atr_period)
    close = df["close"]
    sess = _session_id(df.index)

    valid = ind["or_high"].notna() & ind["or_low"].notna() & ind["atr"].notna() & ind["vol_avg40"].notna()

    breakout_cond = (close > ind["breakout_level"]) & (ind["tick_ratio"] > tick_mult) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    for _, idx in sess.groupby(sess).groups.items():
        idx = idx.sort_values() if hasattr(idx, "sort_values") else idx
        idx_list = list(idx)
        cond_sess = breakout_cond.loc[idx_list]
        entry_positions = np.where(cond_sess.values)[0]
        if len(entry_positions) == 0:
            continue

        entry_pos = entry_positions[0]
        entry_idx = idx_list[entry_pos]
        entries.loc[entry_idx] = True

        or_low_val = ind["or_low"].loc[entry_idx]
        n_sess = len(idx_list)
        exit_bar_by_time = min(entry_pos + hold_bars, n_sess - 1)

        found_exit = False
        for j in range(entry_pos + 1, n_sess):
            cur_idx = idx_list[j]
            if close.loc[cur_idx] < or_low_val:
                exits.loc[cur_idx] = True
                found_exit = True
                break
            if j >= exit_bar_by_time:
                exits.loc[cur_idx] = True
                found_exit = True
                break

        if not found_exit:
            last_idx = idx_list[-1]
            exits.loc[last_idx] = True

    return entries, exits