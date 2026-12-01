import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "er_n": (5, 30, "int"),
    "er_min": (0.2, 0.7, "float"),
    "er_salida": (0.1, 0.5, "float"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, ma_n, er_n, er_min, er_salida, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n).mean().shift(1)

    net_change = (close - close.shift(er_n)).abs()
    path_sum = close.diff().abs().rolling(er_n).sum()
    er = net_change / path_sum.replace(0, np.nan)

    net_signed = close - close.shift(er_n)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(er_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["er"] = er
    out["net_signed"] = net_signed
    out["atr"] = atr
    return out


def generate_signals(df, ma_n, er_n, er_min, er_salida, stop_atr):
    close = df["close"]
    ind = indicators(df, ma_n, er_n, er_min, er_salida, stop_atr)

    ma = ind["ma"]
    er = ind["er"]
    net_signed = ind["net_signed"]
    atr = ind["atr"]

    entries = (
        (close > ma)
        & (er >= er_min)
        & (net_signed > 0)
    ).fillna(False)

    regime_loss = (close < ma).fillna(False)
    efficiency_loss = (er < er_salida).fillna(False)

    entry_price = close.where(entries).ffill()
    hard_stop = (close <= entry_price - stop_atr * atr).fillna(False)

    exits = (regime_loss | efficiency_loss | hard_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits