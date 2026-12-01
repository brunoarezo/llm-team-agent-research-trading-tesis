import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 5, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "vol_mult": (1.1, 3.0, "float"),
    "atr_period": (7, 28, "int"),
    "hold_bars": (2, 12, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_down, k_atr, vol_mult, atr_period, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    down_bar = close < prev_close
    down_streak = down_bar.astype(int).groupby(
        (~down_bar).cumsum()
    ).cumcount() + 1
    down_streak = down_streak.where(down_bar, 0)

    seq_start_close = close.shift(n_down)
    seq_return = (close - seq_start_close) / seq_start_close
    seq_return_atr = (close - seq_start_close) / atr.replace(0, np.nan)

    vol_ma = volume.rolling(20, min_periods=20).mean()
    vol_ratio = volume / vol_ma.replace(0, np.nan)

    session = _session_id(df.index)
    bar_in_session = session.groupby(session).cumcount()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["down_streak"] = down_streak
    out["seq_return"] = seq_return
    out["seq_return_atr"] = seq_return_atr
    out["vol_ratio"] = vol_ratio
    out["bar_in_session"] = bar_in_session
    out["seq_start_close"] = seq_start_close
    return out


def generate_signals(df, n_down, k_atr, vol_mult, atr_period, hold_bars):
    close = df["close"]
    ind = indicators(df, n_down, k_atr, vol_mult, atr_period, hold_bars)

    session = _session_id(df.index)
    is_last_bar_session = session != session.shift(-1)
    is_last_bar_session = is_last_bar_session.fillna(True)

    completed_streak = ind["down_streak"] >= n_down
    big_drop = ind["seq_return_atr"] <= -k_atr
    vol_spike = ind["vol_ratio"] >= vol_mult
    not_first_bar = ind["bar_in_session"] >= n_down

    entries = (
        completed_streak
        & big_drop
        & vol_spike
        & not_first_bar
        & ind["atr"].notna()
        & ind["vol_ratio"].notna()
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    session_arr = session.to_numpy()
    close_arr = close.to_numpy()
    seq_start_arr = ind["seq_start_close"].to_numpy()
    last_bar_arr = is_last_bar_session.to_numpy()

    for pos in entry_positions:
        barrier_level = seq_start_arr[pos]
        cur_session = session_arr[pos]
        exit_pos = None
        for j in range(pos + 1, min(pos + hold_bars, n - 1) + 1):
            if session_arr[j] != cur_session:
                break
            if close_arr[j] > barrier_level:
                exit_pos = j
                break
            if last_bar_arr[j]:
                exit_pos = j
                break
            if j - pos >= hold_bars:
                exit_pos = j
                break
        if exit_pos is None:
            k = pos + 1
            while k < n and session_arr[k] == cur_session:
                k += 1
            exit_pos = min(k, n) - 1
            if exit_pos <= pos:
                exit_pos = min(pos + 1, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits