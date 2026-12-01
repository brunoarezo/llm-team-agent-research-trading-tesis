import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (20, 80, "int"),
    "fast_ma": (3, 15, "int"),
    "target_atr": (1.0, 5.0, "float"),
    "atr_window": (5, 30, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, trend_ma, fast_ma, target_atr, atr_window, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_ma_series = close.rolling(trend_ma).mean()
    trend_ma_ref = trend_ma_series.shift(trend_ma)
    fast_ma_series = close.rolling(fast_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window).mean()

    uptrend = (close > trend_ma_series) & (trend_ma_series > trend_ma_ref)
    pullback = uptrend & (close < fast_ma_series) & (close > trend_ma_series)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma_series
    out["trend_ma_ref"] = trend_ma_ref
    out["fast_ma"] = fast_ma_series
    out["atr"] = atr
    out["uptrend"] = uptrend.astype(float)
    out["pullback"] = pullback.astype(float)
    return out


def generate_signals(df, trend_ma, fast_ma, target_atr, atr_window, max_hold):
    ind = indicators(df, trend_ma, fast_ma, target_atr, atr_window, max_hold)

    close = df["close"]
    high = df["high"]

    uptrend = ind["uptrend"].fillna(0).astype(bool)
    pullback = ind["pullback"].fillna(0).astype(bool)
    trend_ma_series = ind["trend_ma"]
    atr = ind["atr"]

    # Retroceso en T (pullback) seguido de absorción en T+1: cierre supera
    # el máximo de la barra de retroceso, con la tendencia todavía vigente.
    entry_trigger = (
        pullback.shift(1).fillna(False).astype(bool)
        & (close > high.shift(1))
        & uptrend
    )
    structure_break = close < trend_ma_series

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None
    entry_idx = None

    n = len(df)
    for i in range(n):
        if not in_position:
            if bool(entry_trigger.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close.iloc[i]
                entry_idx = i
        else:
            sb = bool(structure_break.iloc[i]) if pd.notna(structure_break.iloc[i]) else False

            atr_val = atr.iloc[i]
            target_hit = False
            if pd.notna(atr_val) and entry_price is not None:
                target_hit = close.iloc[i] >= entry_price + target_atr * atr_val

            held = i - entry_idx if entry_idx is not None else 0
            hold_expired = held >= max_hold

            if sb or target_hit or hold_expired:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                entry_idx = None

    return entries, exits