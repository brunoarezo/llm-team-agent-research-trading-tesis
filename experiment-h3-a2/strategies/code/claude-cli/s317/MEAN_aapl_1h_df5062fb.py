import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.1, 1.2, "float"),
    "sma_n": (50, 200, "int"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_n": (7, 28, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _atr(high, low, close, atr_n):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, gap_min, sma_n, hold_bars, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sess = _session_id(df.index)
    is_first_bar = sess.ne(sess.shift(1))
    is_first_bar.iloc[0] = True

    atr = _atr(high, low, close, atr_n)
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    # Valores de la ultima barra de la sesion anterior (referencia previa a la sesion actual),
    # propagados hacia adelante y solo relevantes en la primera barra de cada sesion.
    prev_close = close.shift(1)
    prev_atr = atr.shift(1)
    prev_sma = sma.shift(1)

    gap = (open_ - prev_close)
    gap_in_atr = gap / prev_atr.replace(0, np.nan)

    uptrend = prev_close > prev_sma

    gap_signal = pd.Series(np.nan, index=df.index)
    gap_signal[is_first_bar] = gap_in_atr[is_first_bar]

    trend_signal = pd.Series(np.nan, index=df.index)
    trend_signal[is_first_bar] = uptrend[is_first_bar].astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "gap_in_atr": gap_signal,
            "uptrend_flag": trend_signal,
            "is_first_bar": is_first_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_min, sma_n, hold_bars, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    n = len(df)

    sess = _session_id(df.index)
    is_first_bar = sess.ne(sess.shift(1))
    is_first_bar.iloc[0] = True

    atr = _atr(high, low, close, atr_n)
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    prev_atr = atr.shift(1)
    prev_sma = sma.shift(1)

    gap = open_ - prev_close
    gap_ok = gap <= -(gap_min * prev_atr)
    trend_ok = prev_close > prev_sma

    entry_condition = is_first_bar & gap_ok & trend_ok & prev_atr.notna() & prev_sma.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entry_condition.to_numpy())[0]

    open_arr = open_.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    last_exit_i = -1
    for i in entry_idx:
        if i <= last_exit_i:
            # Evitar solapamiento con una posicion todavia abierta.
            continue

        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            continue

        entries.iloc[i] = True

        entry_low = low_arr[i]
        stop_level = entry_low - stop_atr * entry_atr

        target_i = min(i + hold_bars, n - 1)

        exit_i = None
        for j in range(i + 1, target_i + 1):
            if close_arr[j] < stop_level:
                exit_i = j
                break
        if exit_i is None:
            exit_i = target_i

        exits.iloc[exit_i] = True
        last_exit_i = exit_i

    return entries, exits