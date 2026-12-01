import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_win": (5, 60, "int"),
    "lookback": (50, 300, "int"),
    "pct_hi": (0.80, 0.98, "float"),
    "pct_exit": (0.30, 0.70, "float"),
    "max_bars": (5, 60, "int"),
}


def indicators(df, rv_win, lookback, pct_hi, pct_exit, max_bars):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(rv_win).std()

    rv_hi_threshold = rv.rolling(lookback).quantile(pct_hi)
    rv_exit_threshold = rv.rolling(lookback).quantile(pct_exit)

    vol_avg = volume.rolling(rv_win).mean()
    tick_exhaustion = (volume < vol_avg).astype(float)

    n = len(df)
    episode_max = pd.Series(np.nan, index=df.index)
    in_episode = pd.Series(False, index=df.index)

    active = False
    cur_max = np.nan

    for i in range(n):
        r = rv.iloc[i]
        hi = rv_hi_threshold.iloc[i]
        ex = rv_exit_threshold.iloc[i]

        if pd.isna(r) or pd.isna(hi) or pd.isna(ex):
            active = False
            cur_max = np.nan
        else:
            if not active:
                if r > hi:
                    active = True
                    cur_max = r
            else:
                if r > cur_max:
                    cur_max = r
                if r < ex:
                    active = False
                    cur_max = np.nan

        episode_max.iloc[i] = cur_max if active else np.nan
        in_episode.iloc[i] = active

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_hi_threshold"] = rv_hi_threshold
    out["rv_exit_threshold"] = rv_exit_threshold
    out["vol_avg"] = vol_avg
    out["tick_exhaustion"] = tick_exhaustion
    out["episode_max_rv"] = episode_max
    out["in_episode"] = in_episode.astype(float)

    return out


def generate_signals(df, rv_win, lookback, pct_hi, pct_exit, max_bars):
    ind = indicators(df, rv_win, lookback, pct_hi, pct_exit, max_bars)

    rv = ind["rv"]
    rv_exit_threshold = ind["rv_exit_threshold"]
    episode_max = ind["episode_max_rv"]
    in_episode = ind["in_episode"] > 0.5
    tick_exhaustion = ind["tick_exhaustion"] > 0.5

    rv_declined = rv < episode_max

    entries_raw = in_episode & rv_declined & tick_exhaustion

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if bool(entries_raw.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            rv_now = rv.iloc[i]
            rv_ex = rv_exit_threshold.iloc[i]
            normalized = (
                (not pd.isna(rv_now))
                and (not pd.isna(rv_ex))
                and (rv_now < rv_ex)
            )
            if normalized or bars_in_position >= max_bars:
                exits.iloc[i] = True
                in_position = False

    return entries, exits