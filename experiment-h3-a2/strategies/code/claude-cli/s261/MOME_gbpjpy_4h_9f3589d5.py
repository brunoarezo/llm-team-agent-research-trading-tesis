import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_n": (10, 100, "int"),
    "comp_k": (0.2, 1.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}


def indicators(df, sma_n, comp_k, atr_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    hour = df.index.hour
    is_session_start = pd.Series((hour >= 4) & (hour < 8), index=df.index)

    regime_ok = close > sma
    compressed = tr < (comp_k * atr)
    upper_third = close_pos > (2.0 / 3.0)

    out = pd.DataFrame(
        {
            "sma": sma,
            "tr": tr,
            "atr": atr,
            "close_pos": close_pos,
            "is_session_start": is_session_start.astype(float),
            "regime_ok": regime_ok.astype(float),
            "compressed": compressed.astype(float),
            "upper_third": upper_third.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, comp_k, atr_n, hold_bars, stop_atr):
    ind = indicators(df, sma_n, comp_k, atr_n, hold_bars, stop_atr)

    session_start = ind["is_session_start"].fillna(0).astype(bool)
    prev_regime_ok = ind["regime_ok"].shift(1).fillna(0).astype(bool)
    prev_compressed = ind["compressed"].shift(1).fillna(0).astype(bool)
    prev_upper_third = ind["upper_third"].shift(1).fillna(0).astype(bool)

    raw_entry = (session_start & prev_regime_ok & prev_compressed & prev_upper_third).values

    open_vals = df["open"].values
    close_vals = df["close"].values
    sma_vals = ind["sma"].values
    atr_vals = ind["atr"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if bars_held >= hold_bars:
                exit_now = True
            elif not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                exit_now = True
            elif not np.isnan(entry_atr) and (entry_price - close_vals[i]) > (stop_atr * entry_atr):
                exit_now = True

            if exit_now:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if raw_entry[i]:
                entries.iat[i] = True
                in_position = True
                entry_price = open_vals[i]
                entry_atr = atr_vals[i - 1] if i > 0 else np.nan
                bars_held = 0

    return entries, exits