import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_lenta": (30, 120, "int"),
    "sma_rapida": (8, 30, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_umbral": (35.0, 50.0, "float"),
    "hold_max": (10, 40, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, sma_lenta, sma_rapida, rsi_n, rsi_umbral, hold_max):
    close = df["close"]
    low = df["low"]

    sma_slow = close.rolling(sma_lenta, min_periods=sma_lenta).mean()
    sma_fast = close.rolling(sma_rapida, min_periods=sma_rapida).mean()
    rsi = _rsi(close, rsi_n)

    regime = (close > sma_slow) & (sma_fast > sma_slow)
    pullback_low = low < sma_fast
    pullback_rsi = rsi < rsi_umbral
    pullback = regime & (pullback_low | pullback_rsi)

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_slow
    out["sma_rapida"] = sma_fast
    out["rsi"] = rsi
    out["regime"] = regime.astype(float)
    out["pullback"] = pullback.astype(float)
    return out


def generate_signals(df, sma_lenta, sma_rapida, rsi_n, rsi_umbral, hold_max):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, sma_lenta, sma_rapida, rsi_n, rsi_umbral, hold_max)
    sma_slow = ind["sma_lenta"]
    sma_fast = ind["sma_rapida"]
    pullback = ind["pullback"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_bar_high = np.nan

    valid = sma_slow.notna() & sma_fast.notna()

    for i in range(n):
        if not in_position:
            if valid.iloc[i] and pullback.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_bar_high = high.iloc[i]
        else:
            bars_in_trade += 1
            c = close.iloc[i]
            sf = sma_fast.iloc[i]
            sl = sma_slow.iloc[i]

            protective_stop = (not np.isnan(sl)) and (c < sl)
            target_exit = (
                (not np.isnan(sf))
                and (c > sf)
                and (c > entry_bar_high)
            )
            time_exit = bars_in_trade >= hold_max

            if protective_stop or target_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_bar_high = np.nan

    return entries, exits