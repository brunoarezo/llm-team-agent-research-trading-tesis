import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "act_window": (2, 6, "int"),
    "act_pct": (10.0, 50.0, "float"),
    "lookback_days": (10, 80, "int"),
    "hold_bars": (3, 30, "int"),
    "tp_atr": (0.5, 3.0, "float"),
}

_BARS_PER_DAY = 24  # timeframe = 1h


def indicators(df, act_window, act_pct, lookback_days, hold_bars, tp_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Actividad reciente: volumen acumulado de las últimas act_window barras (causal).
    activity_sum = volume.rolling(window=int(act_window), min_periods=int(act_window)).sum()

    # Percentil de esa actividad dentro de la ventana de lookback_days (causal: solo pasado).
    lookback_bars = int(lookback_days) * _BARS_PER_DAY

    def _pct_rank(arr):
        last = arr[-1]
        return float(np.mean(arr <= last)) * 100.0

    activity_pct = activity_sum.rolling(
        window=lookback_bars, min_periods=lookback_bars
    ).apply(_pct_rank, raw=True)

    # ATR(14) clasico, causal.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    is_weekend = pd.Series(df.index.dayofweek >= 5, index=df.index)

    out = pd.DataFrame(
        {
            "activity_sum": activity_sum,
            "activity_pct": activity_pct,
            "atr": atr,
            "is_weekend": is_weekend.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, act_window, act_pct, lookback_days, hold_bars, tp_atr):
    ind = indicators(df, act_window, act_pct, lookback_days, hold_bars, tp_atr)
    close = df["close"]

    raw_signal = (ind["is_weekend"] > 0.5) & (ind["activity_pct"] <= float(act_pct))
    raw_signal = raw_signal.fillna(False)

    atr_vals = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    raw_vals = raw_signal.values
    atr_arr = atr_vals.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_tp = (
                not math.isnan(entry_atr)
                and close_vals[i] >= entry_price + float(tp_atr) * entry_atr
            )
            hit_time = bars_in_trade >= int(hold_bars)
            if hit_tp or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if raw_vals[i] and not math.isnan(atr_arr[i]):
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_arr[i]
            bars_in_trade = 0

    # Si queda una posicion abierta al final de la serie, se cierra en la ultima barra.
    if in_position and n > 0:
        exits[n - 1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s