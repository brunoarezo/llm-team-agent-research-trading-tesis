PARAM_SPACE = {
    "ema_period": (10, 30, "int"),
    "atr_period": (10, 30, "int"),
    "keltner_mult": (1.0, 3.0, "float"),
    "drop_pct": (0.5, 4.5, "float"),
    "stop_mult": (0.5, 2.5, "float"),
}


def indicators(df, ema_period, atr_period, keltner_mult, drop_pct, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = tr1.to_frame("a").join(tr2.rename("b")).join(tr3.rename("c")).max(axis=1)

    atr = true_range.rolling(atr_period, min_periods=atr_period).mean()
    ema = close.ewm(span=ema_period, adjust=False, min_periods=ema_period).mean()
    keltner_lower = ema - keltner_mult * atr

    lookback_bars = 30
    rolling_high = high.rolling(lookback_bars, min_periods=lookback_bars).max()
    pct_drop = (rolling_high - close) / rolling_high * 100.0

    out = df[[]].copy()
    out["ema"] = ema
    out["atr"] = atr
    out["keltner_lower"] = keltner_lower
    out["rolling_high"] = rolling_high
    out["pct_drop"] = pct_drop
    out["true_range"] = true_range
    return out


def generate_signals(df, ema_period, atr_period, keltner_mult, drop_pct, stop_mult):
    ind = indicators(df, ema_period, atr_period, keltner_mult, drop_pct, stop_mult)
    close = df["close"]

    ema = ind["ema"]
    atr = ind["atr"]
    keltner_lower = ind["keltner_lower"]
    pct_drop = ind["pct_drop"]
    true_range = ind["true_range"]
    true_range_prev = true_range.shift(1)

    max_hold_bars = 20

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None
    bars_in_position = 0

    n = len(df)
    for i in range(n):
        c = close.iloc[i]
        e = ema.iloc[i]
        a = atr.iloc[i]
        kl = keltner_lower.iloc[i]
        pd_val = pct_drop.iloc[i]
        tr = true_range.iloc[i]
        tr_prev = true_range_prev.iloc[i]

        if not in_position:
            if (
                not pd.isna(kl)
                and not pd.isna(pd_val)
                and not pd.isna(tr)
                and not pd.isna(tr_prev)
                and not pd.isna(a)
                and c < kl
                and pd_val >= drop_pct
                and tr < tr_prev
            ):
                entries.iloc[i] = True
                in_position = True
                entry_price = c
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_target = (not pd.isna(e)) and c > e
            exit_stop = (not pd.isna(a)) and c <= entry_price - stop_mult * a
            exit_time = bars_in_position >= max_hold_bars

            if exit_target or exit_stop or exit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                bars_in_position = 0

    return entries, exits


import pandas as pd