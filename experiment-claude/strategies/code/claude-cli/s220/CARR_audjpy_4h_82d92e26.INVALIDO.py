import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapido": (5, 30, "int"),
    "ma_lento": (30, 120, "int"),
    "atr_n": (7, 40, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, ma_rapido, ma_lento, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapido = close.rolling(ma_rapido, min_periods=ma_rapido).mean()
    sma_lento = close.rolling(ma_lento, min_periods=ma_lento).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_rapido"] = sma_rapido
    out["sma_lento"] = sma_lento
    out["atr"] = atr
    out["trend_ok"] = ((close > sma_lento) & (sma_rapido > sma_lento)).astype(float)
    return out


def generate_signals(df, ma_rapido, ma_lento, atr_n, stop_atr):
    ind = indicators(df, ma_rapido, ma_lento, atr_n, stop_atr)

    close = np.array(df["close"].to_numpy(), dtype=float, copy=True)
    sma_rapido = np.array(ind["sma_rapido"].to_numpy(), dtype=float, copy=True)
    sma_lento = np.array(ind["sma_lento"].to_numpy(), dtype=float, copy=True)
    atr = np.array(ind["atr"].to_numpy(), dtype=float, copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_condition = (close > sma_lento) & (sma_rapido > sma_lento)
    valid = ~np.isnan(sma_lento) & ~np.isnan(sma_rapido) & ~np.isnan(atr)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if not valid[i]:
            continue

        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
        else:
            trend_exit = close[i] < sma_rapido[i]
            price_move = close[i] - entry_price
            stop_exit = price_move < (-stop_atr * atr[i])

            if trend_exit or stop_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits