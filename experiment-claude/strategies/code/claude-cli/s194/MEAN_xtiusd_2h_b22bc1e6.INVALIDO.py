import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_last_bars": (1, 6, "int"),
    "k_std": (0.5, 3.0, "float"),
    "daily_vol_window": (20, 120, "int"),
    "vol_median_window": (50, 200, "int"),
    "hold_bars": (3, 15, "int"),
}


def _compute_core(df, n_last_bars, k_std, daily_vol_window, vol_median_window, hold_bars):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]
    idx = df.index

    day_key = idx.normalize()

    # Open of the first bar seen so far this calendar day. "first" is always the
    # earliest timestamp of the group, i.e. at or before every other bar in it,
    # so this never reaches into bars that haven't happened yet.
    session_open = open_.groupby(day_key).transform("first")
    cum_return_friday = (close - session_open) / session_open

    # Last Thursday close: hold each Thursday bar's own close via ffill, which
    # only ever propagates a value forward in time. Once Thursday is over, the
    # value stays frozen at Thursday's final bar close for Friday/weekend/next
    # week, until the next Thursday updates it. No look-ahead.
    is_thursday = idx.dayofweek == 3
    thursday_close_raw = close.where(is_thursday)
    thursday_close = thursday_close_raw.ffill()

    # Daily close (per calendar day), then daily returns, then trailing std
    # over `daily_vol_window` sessions, then lag the WHOLE daily series by one
    # day before mapping it back onto intraday bars. Any bar on day D therefore
    # only ever sees volatility computed from closes through day D-1 (already
    # fully realized before day D starts) — never from day D itself.
    daily_close = close.groupby(day_key).last()
    daily_ret = daily_close.pct_change()
    min_p = max(5, daily_vol_window // 3)
    daily_vol = daily_ret.rolling(daily_vol_window, min_periods=min_p).std()
    daily_vol_lagged = daily_vol.shift(1)
    daily_vol_bar = daily_vol_lagged.reindex(day_key)
    daily_vol_bar.index = idx

    # Trailing (backward-looking) rolling median of volume, current bar included.
    vol_min_p = max(5, vol_median_window // 4)
    volume_median = volume.rolling(vol_median_window, min_periods=vol_min_p).median()

    # Position of the bar inside its own calendar day, from the bar's own
    # timestamp only (assumes a fixed 24h / 2h = 12-bar grid).
    bars_per_day = 12
    bar_of_day = (idx.hour // 2).astype(int)
    late_session = bar_of_day >= (bars_per_day - n_last_bars)

    is_friday = idx.dayofweek == 4

    drop_threshold = -k_std * daily_vol_bar

    out = pd.DataFrame(index=idx)
    out["session_open"] = session_open
    out["cum_return_friday"] = cum_return_friday
    out["thursday_close"] = thursday_close
    out["daily_vol_60"] = daily_vol_bar
    out["drop_threshold"] = drop_threshold
    out["volume_median"] = volume_median
    out["bar_of_day"] = bar_of_day
    out["is_friday"] = is_friday.astype(int)
    out["late_session"] = late_session.astype(int)

    return out


def indicators(df, n_last_bars, k_std, daily_vol_window, vol_median_window, hold_bars):
    return _compute_core(df, n_last_bars, k_std, daily_vol_window, vol_median_window, hold_bars)


def generate_signals(df, n_last_bars, k_std, daily_vol_window, vol_median_window, hold_bars):
    ind = _compute_core(df, n_last_bars, k_std, daily_vol_window, vol_median_window, hold_bars)

    close = df["close"]
    volume = df["volume"]

    is_friday = ind["is_friday"].astype(bool)
    late_session = ind["late_session"].astype(bool)
    cum_return_friday = ind["cum_return_friday"]
    drop_threshold = ind["drop_threshold"]
    volume_median = ind["volume_median"]
    thursday_close = ind["thursday_close"]

    tick_filter = volume > volume_median
    return_negative = cum_return_friday < 0
    extreme_drop = cum_return_friday < drop_threshold

    entries = (
        is_friday & late_session & return_negative & extreme_drop & tick_filter
    ).fillna(False).astype(bool)

    price_exit = (close > thursday_close) & thursday_close.notna()
    time_exit = entries.shift(hold_bars, fill_value=False)
    exits = (price_exit | time_exit).fillna(False).astype(bool)

    return entries, exits