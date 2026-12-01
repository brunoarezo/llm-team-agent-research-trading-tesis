import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "filtro_atr": (0.0, 3.0, "float"),
    "entry_offset": (0, 6, "int"),
    "hold_bars": (1, 24, "int"),
    "tp_pct": (0.005, 0.05, "float"),
}


def indicators(df, lookback, filtro_atr, entry_offset, hold_bars, tp_pct):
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
    atr14 = tr.rolling(14, min_periods=14).mean()

    roll_max_high = high.rolling(lookback, min_periods=lookback).max()
    threshold = roll_max_high - filtro_atr * atr14
    dist_to_threshold = close - threshold

    dayofweek = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "atr14": atr14,
            "roll_max_high": roll_max_high,
            "threshold": threshold,
            "dist_to_threshold": dist_to_threshold,
            "dayofweek": dayofweek,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, filtro_atr, entry_offset, hold_bars, tp_pct):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    if n == 0:
        return entries, exits

    ind = indicators(df, lookback, filtro_atr, entry_offset, hold_bars, tp_pct)
    threshold = ind["threshold"]
    close = df["close"]
    dow = df.index.dayofweek  # 0=Lunes ... 4=Viernes, 5=Sabado, 6=Domingo
    dates = df.index.normalize()

    is_friday = (dow == 4)
    friday_positions = np.where(is_friday)[0]
    if len(friday_positions) == 0:
        return entries, exits

    friday_dates = dates[friday_positions]

    # Para cada fecha de viernes, se guarda su ULTIMA posicion disponible
    # (al iterar en orden creciente, la ultima asignacion prevalece).
    last_friday_pos_per_date = {}
    for pos, d in zip(friday_positions, friday_dates):
        last_friday_pos_per_date[d] = pos

    for d, last_pos in last_friday_pos_per_date.items():
        day_positions = friday_positions[friday_dates == d]
        first_pos = day_positions.min()

        entry_pos = last_pos - entry_offset
        if entry_pos < first_pos:
            entry_pos = first_pos
        if entry_pos < 0 or entry_pos >= n:
            continue

        thr = threshold.iloc[entry_pos]
        entry_price = close.iloc[entry_pos]
        if pd.isna(thr) or pd.isna(entry_price):
            continue
        if not (entry_price < thr):
            continue

        # Buscar la reapertura del lunes siguiente (primera barra con dow==0
        # despues del viernes de entrada).
        search_start = entry_pos + 1
        if search_start >= n:
            continue
        remaining_dow = dow[search_start:]
        monday_hits = np.where(remaining_dow == 0)[0]
        if len(monday_hits) == 0:
            continue
        reopen_pos = search_start + monday_hits[0]

        scheduled_exit_pos = reopen_pos + hold_bars
        if scheduled_exit_pos >= n:
            scheduled_exit_pos = n - 1
        if scheduled_exit_pos < entry_pos + 1:
            continue

        tp_price = entry_price * (1.0 + tp_pct)
        window_close = close.iloc[entry_pos + 1: scheduled_exit_pos + 1]
        tp_hits = window_close[window_close >= tp_price]

        if len(tp_hits) > 0:
            exit_pos = df.index.get_loc(tp_hits.index[0])
        else:
            exit_pos = scheduled_exit_pos

        entries.iloc[entry_pos] = True
        exits.iloc[exit_pos] = True

    return entries, exits