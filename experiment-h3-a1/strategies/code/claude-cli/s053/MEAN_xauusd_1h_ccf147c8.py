import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "k_drop": (0.3, 2.5, "float"),
    "m_profit": (0.3, 2.5, "float"),
    "s_stop": (0.3, 2.5, "float"),
}


def indicators(df, atr_period, k_drop, m_profit, s_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    day = df.index.floor("D")

    asian_mask = hour < 6
    open_asian = open_.where(asian_mask)
    session_open = open_asian.groupby(day).transform("first")

    cum_change = close - session_open

    low_asian = low.where(asian_mask)

    def _prior_running_min(s):
        return s.cummin().shift(1)

    session_min_prior = low_asian.groupby(day).transform(_prior_running_min)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_open"] = session_open
    out["cum_change"] = cum_change
    out["session_min_prior"] = session_min_prior
    out["hour"] = hour
    return out


def generate_signals(df, atr_period, k_drop, m_profit, s_stop):
    ind = indicators(df, atr_period, k_drop, m_profit, s_stop)

    atr = ind["atr"]
    cum_change = ind["cum_change"]
    session_min_prior = ind["session_min_prior"]
    hour = ind["hour"]
    close = df["close"]

    asian_mask = hour < 6
    valid_ref = ind["session_open"].notna() & atr.notna()

    entries = (
        asian_mask
        & valid_ref
        & session_min_prior.notna()
        & (cum_change < -k_drop * atr)
        & (close > session_min_prior)
    )

    time_exit = hour == 9
    profit_exit = valid_ref & (cum_change > m_profit * atr)
    stop_exit = valid_ref & (cum_change < -s_stop * atr)

    exits = time_exit | profit_exit | stop_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits