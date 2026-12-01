import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tail": (1, 4, "int"),
    "k_sig": (0.5, 3.0, "float"),
    "n_vol": (40, 250, "int"),
    "n_trend": (100, 300, "int"),
    "n_hold": (1, 6, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_tail, k_sig, n_vol, n_trend, n_hold):
    close = df["close"]
    ret = close.pct_change()

    hourly_std = ret.rolling(n_vol, min_periods=n_vol).std()
    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()

    tail_ret = ret.rolling(n_tail, min_periods=n_tail).sum()

    sess = _session_id(df.index)
    next_sess = sess.shift(-1)
    is_last_bar_of_day = (next_sess != sess) & next_sess.notna()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["tail_ret"] = tail_ret
    out["hourly_std"] = hourly_std
    out["sma_trend"] = sma_trend
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    out["weak_close_threshold"] = -k_sig * hourly_std
    out["above_trend"] = (close > sma_trend).astype(float)
    return out


def generate_signals(df, n_tail, k_sig, n_vol, n_trend, n_hold):
    close = df["close"]
    ret = close.pct_change()

    hourly_std = ret.rolling(n_vol, min_periods=n_vol).std()
    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()
    tail_ret = ret.rolling(n_tail, min_periods=n_tail).sum()

    sess = _session_id(df.index)
    next_sess = sess.shift(-1)
    is_last_bar_of_day = (next_sess != sess) & next_sess.notna()

    weak_close = tail_ret < (-k_sig * hourly_std)
    above_trend = close > sma_trend

    entry_condition = is_last_bar_of_day & weak_close & above_trend & hourly_std.notna() & sma_trend.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entry_condition.values)[0]

    for pos in entry_positions:
        entries.iloc[pos] = True

        exit_pos = min(pos + n_hold, n - 1)
        if exit_pos <= pos:
            continue

        entry_price = close.iloc[pos]
        entry_std = hourly_std.iloc[pos]
        tp_level = 1.5

        forced_exit_pos = exit_pos
        early_exit_pos = None
        if pd.notna(entry_std) and entry_std > 0:
            for j in range(pos + 1, forced_exit_pos + 1):
                cum_ret = (close.iloc[j] / entry_price) - 1.0
                if cum_ret > tp_level * entry_std:
                    early_exit_pos = j
                    break

        final_exit_pos = early_exit_pos if early_exit_pos is not None else forced_exit_pos
        exits.iloc[final_exit_pos] = True

    return entries, exits