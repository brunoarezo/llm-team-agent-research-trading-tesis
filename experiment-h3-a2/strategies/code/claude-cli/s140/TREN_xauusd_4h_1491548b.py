import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (20, 100, "int"),
    "mom_n": (2, 16, "int"),
    "hold_max": (3, 20, "int"),
    "pos_thresh": (0.5, 0.9, "float"),
}


def indicators(df, sma_n, mom_n, hold_max, pos_thresh):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()
    mom_ret = close.pct_change(periods=mom_n)
    close_ago = close.shift(mom_n)

    bar_range = (high - low).replace(0.0, np.nan)
    bar_pos = (close - low) / bar_range

    # nivel de stop estructural: minimo de los `mom_n` bares PREVIOS (excluye la barra actual)
    stop_level = low.rolling(window=mom_n, min_periods=mom_n).min().shift(1)

    out = pd.DataFrame(
        {
            "sma": sma,
            "mom_ret": mom_ret,
            "close_ago": close_ago,
            "bar_pos": bar_pos,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, mom_n, hold_max, pos_thresh):
    ind = indicators(df, sma_n, mom_n, hold_max, pos_thresh)
    close = df["close"]
    n = len(df)

    valid = (
        ind["sma"].notna()
        & ind["mom_ret"].notna()
        & ind["close_ago"].notna()
        & ind["stop_level"].notna()
        & ind["bar_pos"].notna()
    ).to_numpy(copy=True)

    entry_cond = (
        (close > ind["sma"])
        & (ind["mom_ret"] > 0)
        & (close > ind["close_ago"])
        & (ind["bar_pos"] > pos_thresh)
    ).to_numpy(copy=True)

    below_sma = (close < ind["sma"]).to_numpy(copy=True)
    stop_break = (close < ind["stop_level"]).to_numpy(copy=True)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            do_exit = bool(below_sma[i]) or bool(stop_break[i]) or (bars_in_trade >= hold_max)
            if do_exit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if bool(valid[i]) and bool(entry_cond[i]):
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s