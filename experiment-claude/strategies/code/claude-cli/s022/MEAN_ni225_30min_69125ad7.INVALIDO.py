import numpy as np
import pandas as pd

PARAM_SPACE = {
    "gap_threshold": (0.002, 0.02, "float"),
    "lookback_days": (10, 60, "int"),
    "gap_percentile": (0.5, 0.95, "float"),
    "recovery_frac": (0.2, 0.9, "float"),
    "max_hold_bars": (3, 15, "int"),
}

_SESSION_CLOSE_TIME = pd.Timestamp("15:00").time()


def _core(df, gap_threshold, lookback_days, gap_percentile, recovery_frac, max_hold_bars):
    day = pd.Series(df.index.date, index=df.index)
    first_bar = day.ne(day.shift(1))

    daily_close = df["close"].groupby(day).last()
    daily_close_prev = daily_close.shift(1)
    prev_close = day.map(daily_close_prev)

    raw_gap = pd.Series(np.nan, index=df.index)
    raw_gap[first_bar] = df["open"][first_bar] / prev_close[first_bar] - 1.0
    gap_abs = raw_gap.abs()

    daily_gap_abs = pd.Series(
        np.where(first_bar, gap_abs, np.nan), index=df.index
    ).groupby(day).first()
    min_periods = max(5, lookback_days // 2)
    rolling_gap_q = (
        daily_gap_abs.shift(1)
        .rolling(lookback_days, min_periods=min_periods)
        .quantile(gap_percentile)
    )
    gap_threshold_dynamic = day.map(rolling_gap_q)

    bars_since_open = df.groupby(day).cumcount()

    entries_raw = (
        first_bar
        & prev_close.notna()
        & raw_gap.notna()
        & (raw_gap < -gap_threshold)
        & gap_threshold_dynamic.notna()
        & (gap_abs > gap_threshold_dynamic)
    )

    entry_price_series = pd.Series(
        np.where(entries_raw, df["close"], np.nan), index=df.index
    )
    entry_price = entry_price_series.groupby(day).ffill()

    recovery_target = entry_price + recovery_frac * (prev_close - entry_price)

    bar_time = pd.Series(df.index.time, index=df.index)
    session_close_flag = bar_time >= _SESSION_CLOSE_TIME
    time_stop_flag = bars_since_open >= max_hold_bars
    recovered_flag = df["close"] >= recovery_target

    exits_raw = (
        entry_price.notna()
        & (~entries_raw)
        & (recovered_flag | time_stop_flag | session_close_flag)
    )

    return {
        "gap": raw_gap,
        "gap_abs": gap_abs,
        "gap_threshold_dynamic": gap_threshold_dynamic,
        "entry_price": entry_price,
        "recovery_target": recovery_target,
        "bars_since_open": bars_since_open.astype(float),
        "entries_raw": entries_raw,
        "exits_raw": exits_raw,
    }


def indicators(df, gap_threshold, lookback_days, gap_percentile, recovery_frac, max_hold_bars):
    core = _core(df, gap_threshold, lookback_days, gap_percentile, recovery_frac, max_hold_bars)
    return pd.DataFrame(
        {
            "gap": core["gap"],
            "gap_abs": core["gap_abs"],
            "gap_threshold_dynamic": core["gap_threshold_dynamic"],
            "entry_price": core["entry_price"],
            "recovery_target": core["recovery_target"],
            "bars_since_open": core["bars_since_open"],
        },
        index=df.index,
    )


def generate_signals(df, gap_threshold, lookback_days, gap_percentile, recovery_frac, max_hold_bars):
    core = _core(df, gap_threshold, lookback_days, gap_percentile, recovery_frac, max_hold_bars)
    entries = core["entries_raw"].fillna(False).astype(bool)
    exits = core["exits_raw"].fillna(False).astype(bool)
    return entries, exits