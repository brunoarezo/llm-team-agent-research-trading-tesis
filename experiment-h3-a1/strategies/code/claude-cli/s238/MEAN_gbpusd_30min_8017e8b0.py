import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_fix": (12, 20, "int"),
    "atr_n": (8, 40, "int"),
    "umbral": (0.5, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "take": (0.5, 3.0, "float"),
}


def indicators(df, hora_fix, atr_n, umbral, hold_bars, take):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - close.shift(1)

    is_fix_bar = (df.index.hour == hora_fix) & (df.index.minute == 0)

    m = (bar_return / atr).where(is_fix_bar)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["tr"] = tr
    out["bar_return"] = bar_return
    out["is_fix_bar"] = is_fix_bar
    out["m"] = m
    return out


def generate_signals(df, hora_fix, atr_n, umbral, hold_bars, take):
    ind = indicators(df, hora_fix, atr_n, umbral, hold_bars, take)
    close = df["close"]
    atr = ind["atr"]
    m = ind["m"]

    fix_signal = m < -umbral
    entry_signal = fix_signal.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0
    in_position = False

    entry_idx_list = df.index

    for i in range(len(df)):
        idx = entry_idx_list[i]

        if in_position:
            bars_in_trade += 1
            cum_return = close.iloc[i] - entry_price
            take_hit = (
                not np.isnan(entry_atr)
                and entry_atr > 0
                and cum_return > take * entry_atr
            )
            if bars_in_trade >= hold_bars or take_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if bool(entry_signal.iloc[i]) and not np.isnan(atr.iloc[i]):
            entries.iloc[i] = True
            in_position = True
            entry_price = df["open"].iloc[i]
            entry_atr = atr.iloc[i]
            bars_in_trade = 0

    return entries, exits