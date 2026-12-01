import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (10, 80, "int"),
    "vol_len": (5, 40, "int"),
    "vol_pct": (0.2, 0.95, "float"),
    "hold_open_bars": (1, 5, "int"),
}


def _session_date(index):
    return pd.Series(index, index=index).index.normalize()


def _last_bar_of_day_mask(df):
    dates = df.index.normalize()
    next_date = dates.to_series().shift(-1).values
    is_last = pd.Series(dates.values != pd.Series(next_date, index=df.index).values, index=df.index)
    is_last.iloc[-1] = True
    return is_last


def _nth_bar_of_day_mask(df, n):
    dates = df.index.normalize()
    date_series = pd.Series(dates, index=df.index)
    bar_num = date_series.groupby(date_series.values).cumcount() + 1
    return bar_num == n


def indicators(df, sma_len, vol_len, vol_pct, hold_open_bars):
    close = df["close"]

    sma = close.rolling(window=sma_len, min_periods=sma_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_len, min_periods=vol_len).std()

    vol_rank = realized_vol.rolling(window=250, min_periods=50).apply(
        lambda x: (x.iloc[:-1] < x.iloc[-1]).mean() if len(x) > 1 else np.nan,
        raw=False,
    )

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["close_above_sma"] = (close > sma).astype(float)
    return out


def generate_signals(df, sma_len, vol_len, vol_pct, hold_open_bars):
    close = df["close"]

    sma = close.rolling(window=sma_len, min_periods=sma_len).mean()
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_len, min_periods=vol_len).std()

    vol_rank = realized_vol.rolling(window=250, min_periods=50).apply(
        lambda x: (x.iloc[:-1] < x.iloc[-1]).mean() if len(x) > 1 else np.nan,
        raw=False,
    )

    is_last_bar = _last_bar_of_day_mask(df)
    is_entry_hold_bar = _nth_bar_of_day_mask(df, hold_open_bars)

    cond_trend = close > sma
    cond_vol = vol_rank < vol_pct

    entries = is_last_bar & cond_trend & cond_vol
    entries = entries.fillna(False)

    exits = is_entry_hold_bar
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits