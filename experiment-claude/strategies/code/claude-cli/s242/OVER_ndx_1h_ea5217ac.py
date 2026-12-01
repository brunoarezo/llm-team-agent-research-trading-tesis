import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "atr_n": (5, 30, "int"),
    "rango_mult": (0.3, 1.5, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_mult": (1.0, 4.0, "float"),
}


def indicators(df, entry_hour, atr_n, rango_mult, hold_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low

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

    hour = df.index.hour
    is_session_hour = pd.Series(hour == entry_hour, index=df.index)

    avg_range_hour = pd.Series(np.nan, index=df.index)
    avg_vol_hour = pd.Series(np.nan, index=df.index)

    idx_hour = df.index[is_session_hour]
    if len(idx_hour) > 0:
        # media móvil calculada solo sobre barras previas a la misma hora
        # (mismo momento del cierre americano en sesiones anteriores),
        # nunca sobre la barra actual ni sobre datos futuros.
        rng_hour = rng.loc[idx_hour].rolling(atr_n, min_periods=atr_n).mean().shift(1)
        vol_hour = volume.loc[idx_hour].rolling(atr_n, min_periods=atr_n).mean().shift(1)
        avg_range_hour.loc[idx_hour] = rng_hour
        avg_vol_hour.loc[idx_hour] = vol_hour

    range_threshold = rango_mult * avg_range_hour
    stop_distance = stop_mult * atr

    out = pd.DataFrame(
        {
            "range": rng,
            "avg_range_hour": avg_range_hour,
            "range_threshold": range_threshold,
            "tick_volume": volume,
            "avg_vol_hour": avg_vol_hour,
            "atr": atr,
            "stop_distance": stop_distance,
            "is_session_hour": is_session_hour.astype(float),
        },
        index=df.index,
    )
    # hold_bars no genera un indicador continuo propio: define cuántas barras
    # se mantiene la posición abierta y se usa directamente en generate_signals.
    _ = hold_bars
    return out


def generate_signals(df, entry_hour, atr_n, rango_mult, hold_bars, stop_mult):
    ind = indicators(df, entry_hour, atr_n, rango_mult, hold_bars, stop_mult)

    is_session_hour = ind["is_session_hour"].astype(bool)
    rng = ind["range"]
    avg_range_hour = ind["avg_range_hour"]
    tick_volume = ind["tick_volume"]
    avg_vol_hour = ind["avg_vol_hour"]
    atr = ind["atr"]

    raw_entry = (
        is_session_hour
        & (rng < rango_mult * avg_range_hour)
        & (tick_volume < avg_vol_hour)
        & atr.notna()
    )
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entry_arr = raw_entry.to_numpy()
    atr_arr = atr.to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_i = -1
    stop_price = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_i
            stop_hit = (not np.isnan(stop_price)) and (low_arr[i] <= stop_price)
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                final_exits[i] = True
                in_pos = False

        if (not in_pos) and entry_arr[i]:
            a = atr_arr[i]
            if not np.isnan(a):
                final_entries[i] = True
                in_pos = True
                entry_i = i
                stop_price = close_arr[i] - stop_mult * a

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)
    return entries, exits