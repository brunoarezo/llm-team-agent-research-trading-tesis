import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 40, "int"),            # lookback para el retorno y para el ATR
    "k": (1.0, 4.0, "float"),       # extension minima en ATRs para disparar la entrada
    "target_mult": (0.2, 1.5, "float"),  # objetivo de beneficio en multiplos de ATR
    "stop_mult": (0.5, 3.0, "float"),    # stop de perdida en multiplos de ATR
    "hold_max": (5, 60, "int"),     # barras maximas en la operacion
}


def indicators(df, n, k, target_mult, stop_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n, min_periods=n).mean()
    ret_n = (close - close.shift(n)) / atr
    body = close - open_

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_n": ret_n,
            "body": body,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, target_mult, stop_mult, hold_max):
    ind = indicators(df, n, k, target_mult, stop_mult, hold_max)
    atr = ind["atr"]
    ret_n = ind["ret_n"]
    close = df["close"]
    open_ = df["open"]

    raw_entry = (ret_n <= -k) & (close > open_) & atr.notna() & ret_n.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    open_vals = open_.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_in_trade = 0

    n_bars = len(df)
    for i in range(n_bars):
        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0
                entries.iloc[i] = True
        else:
            bars_in_trade += 1
            c = close_vals[i]

            target_hit = c >= entry_price + target_mult * entry_atr
            stop_hit = c <= entry_price - stop_mult * entry_atr
            time_hit = bars_in_trade >= hold_max

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False

    return entries, exits