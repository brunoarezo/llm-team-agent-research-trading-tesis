import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (12, 40, "int"),
    "squeeze_pct": (0.2, 0.4, "float"),
    "trail_atr": (1.5, 3.5, "float"),
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, lookback, squeeze_pct, trail_atr):
    atr = _atr(df, 14)
    atr_rank = atr.rolling(250, min_periods=250).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )
    rolling_high = df["high"].rolling(lookback, min_periods=lookback).max().shift(1)
    close_hour = df.index.to_series().dt.hour.set_axis(df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_rank
    out["rolling_high"] = rolling_high
    out["close_hour"] = close_hour
    out["squeeze_threshold"] = squeeze_pct
    out["trail_atr_mult"] = trail_atr
    return out


def generate_signals(df, lookback, squeeze_pct, trail_atr):
    ind = indicators(df, lookback, squeeze_pct, trail_atr)

    atr = ind["atr"]
    atr_pct_rank = ind["atr_pct_rank"]
    rolling_high = ind["rolling_high"]
    close_hour = ind["close_hour"]

    is_squeeze = atr_pct_rank <= squeeze_pct
    is_breakout = df["close"] > rolling_high
    in_ny_overlap = (close_hour >= 14) & (close_hour <= 20)

    entries = (is_squeeze & is_breakout & in_ny_overlap).fillna(False)

    close = df["close"]
    running_max_close = close.copy()
    entry_active = False
    peak = np.nan
    exits = pd.Series(False, index=df.index)

    weekday = df.index.to_series().dt.weekday.set_axis(df.index)
    is_friday = weekday == 4
    next_weekday = weekday.shift(-0)  # placeholder, not used for lookahead

    for i in range(len(df)):
        idx = df.index[i]
        c = close.iloc[i]
        a = atr.iloc[i]

        if entry_active:
            if c > peak:
                peak = c
            trail_stop = peak - trail_atr * a if not np.isnan(a) else np.nan
            friday_force_exit = is_friday.iloc[i]

            if (not np.isnan(trail_stop) and c <= trail_stop) or friday_force_exit:
                exits.iloc[i] = True
                entry_active = False
                peak = np.nan
                continue

        if (not entry_active) and bool(entries.iloc[i]):
            entry_active = True
            peak = c

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits