import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (0.5, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "stop_k": (1.0, 5.0, "float"),
}


def indicators(df, w, n_vol, stop_k):
    open_ = df["open"]
    close = df["close"]
    date = df.index.normalize()

    session_open = open_.groupby(date).transform("first")
    session_close = close.groupby(date).transform("last")
    is_last_bar = date != date.shift(-1)
    is_last_bar = is_last_bar.fillna(True)

    session_ret = (session_close / session_open) - 1.0

    daily_close = close.groupby(date).last()
    daily_ret = daily_close.pct_change()
    daily_vol = daily_ret.rolling(n_vol, min_periods=n_vol).std()

    daily_vol_series = daily_vol.reindex(date).to_numpy()
    daily_vol_series = pd.Series(daily_vol_series, index=df.index)
    daily_vol_prev = daily_vol_series.groupby(date).transform("first")

    threshold = -w * daily_vol_prev

    is_first_bar = date != date.shift(1)
    is_first_bar = is_first_bar.fillna(True)

    prev_session_open = session_open.groupby(date).transform("first")
    gap_ret = (open_ / prev_session_open.shift(1).where(is_first_bar).ffill()) - 1.0

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_ret
    out["daily_vol_prev"] = daily_vol_prev
    out["entry_threshold"] = threshold
    out["is_last_bar"] = is_last_bar
    out["is_first_bar"] = is_first_bar
    out["gap_return"] = gap_ret
    out["gap_stop_threshold"] = -stop_k * daily_vol_prev
    return out


def generate_signals(df, w, n_vol, stop_k):
    ind = indicators(df, w, n_vol, stop_k)

    entries = (
        ind["is_last_bar"]
        & ind["session_return"].notna()
        & ind["daily_vol_prev"].notna()
        & (ind["session_return"] <= ind["entry_threshold"])
    )

    exits = ind["is_first_bar"].fillna(False)
    exits = exits & exits.astype(bool)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits