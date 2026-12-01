import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 60, "int"),
    "pct_compresion": (0.05, 0.45, "float"),
    "pct_salida": (0.45, 0.90, "float"),
    "n_rank": (60, 600, "int"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_atr, pct_compresion, pct_salida, n_rank, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    ret_cc = close.pct_change()
    std_cc = ret_cc.rolling(window=n_atr, min_periods=n_atr).std()
    std_cc_scaled = std_cc * close

    compression_ratio = atr / std_cc_scaled.replace(0, np.nan)

    rank_pct = compression_ratio.rolling(window=n_rank, min_periods=n_rank).rank(pct=True)

    sma_n_atr = close.rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "std_cc_scaled": std_cc_scaled,
            "compression_ratio": compression_ratio,
            "compression_rank_pct": rank_pct,
            "sma_n_atr": sma_n_atr,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, pct_compresion, pct_salida, n_rank, hold_max):
    ind = indicators(df, n_atr, pct_compresion, pct_salida, n_rank, hold_max)

    rank_pct = ind["compression_rank_pct"]
    close = ind["close"]
    sma = ind["sma_n_atr"]

    valid = rank_pct.notna() & sma.notna()

    entry_condition = valid & (rank_pct < pct_compresion) & (close > sma)
    exit_condition_signal = valid & (rank_pct > pct_salida)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_arr = entry_condition.values
    exit_sig_arr = exit_condition_signal.values
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_sig_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits