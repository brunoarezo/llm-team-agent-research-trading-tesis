import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (20, 100, "int"),
    "vol_lookback": (50, 150, "int"),
    "atr_period": (10, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, n_rapida, n_lenta, vol_lookback, atr_period, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_fast = close.rolling(n_rapida).mean()
    sma_slow = close.rolling(n_lenta).mean()

    # Participación: volumen de tics acumulado en la ventana rápida vs.
    # su mediana histórica (todo calculado sobre barras cerradas).
    vol_sum = volume.rolling(n_rapida).sum()
    vol_median = vol_sum.rolling(vol_lookback).median()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    # Referencia diagnóstica del nivel de trailing (no path-dependent
    # respecto a una entrada concreta, solo para inspección visual).
    trailing_ref = high.cummax() - stop_atr * atr

    out = pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "vol_sum": vol_sum,
            "vol_median": vol_median,
            "atr": atr,
            "trailing_ref": trailing_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rapida, n_lenta, vol_lookback, atr_period, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_fast = close.rolling(n_rapida).mean()
    sma_slow = close.rolling(n_lenta).mean()

    cross_up = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
    cross_down = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))

    vol_sum = volume.rolling(n_rapida).sum()
    vol_median = vol_sum.rolling(vol_lookback).median()
    participation_ok = vol_sum > vol_median

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    raw_entry = (cross_up & participation_ok).fillna(False)
    cross_down = cross_down.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    high_vals = high.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values
    cross_down_vals = cross_down.values

    in_position = False
    highest_since_entry = -np.inf

    for i in range(n):
        if in_position:
            if high_vals[i] > highest_since_entry:
                highest_since_entry = high_vals[i]

            if not np.isnan(atr_vals[i]):
                stop_level = highest_since_entry - stop_atr * atr_vals[i]
            else:
                stop_level = -np.inf

            exit_signal = cross_down_vals[i] or (close_vals[i] < stop_level)

            if exit_signal:
                exits[i] = True
                in_position = False
                highest_since_entry = -np.inf
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                highest_since_entry = high_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits