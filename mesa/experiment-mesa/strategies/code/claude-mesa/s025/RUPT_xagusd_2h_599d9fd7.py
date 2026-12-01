import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (8, 48, "int"),
    "buf_atr": (0.05, 0.6, "float"),
    "h_start": (8, 18, "int"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, k, buf_atr, h_start, hold_bars):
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

    # ATR(24) de barras hasta t-1 (disponible en t)
    atr24 = tr.rolling(window=24, min_periods=24).mean().shift(1)

    # M(t) = max(high[t-k..t-1])
    m_level = high.rolling(window=k, min_periods=k).max().shift(1)

    upper_band = m_level + buf_atr * atr24
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "M": m_level,
            "ATR24": atr24,
            "upper_band": upper_band,
            "hour": hour,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, buf_atr, h_start, hold_bars):
    ind = indicators(df, k, buf_atr, h_start, hold_bars)

    n = len(df)
    hour = ind["hour"].to_numpy()
    close = ind["close"].to_numpy()
    m_level = ind["M"].to_numpy()
    atr24 = ind["ATR24"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    count = 0
    m_entry = np.nan

    for t in range(n):
        if not in_position:
            h = hour[t]
            if h != 0 and h_start <= h <= 22:
                mv = m_level[t]
                av = atr24[t]
                if not np.isnan(mv) and not np.isnan(av):
                    if close[t] > mv + buf_atr * av:
                        entries[t] = True
                        in_position = True
                        m_entry = mv
                        count = 0
                        pending_exit = False
                        continue
        else:
            if not pending_exit:
                av = atr24[t]
                if not np.isnan(av) and not np.isnan(m_entry):
                    if close[t] < m_entry - buf_atr * av:
                        pending_exit = True

            if hour[t] != 0:
                count += 1
                if pending_exit or count >= hold_bars:
                    exits[t] = True
                    in_position = False
                    pending_exit = False
                    count = 0
                    m_entry = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits