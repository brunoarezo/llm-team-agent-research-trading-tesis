import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_debilidad": (0.1, 2.0, "float"),
    "hold_bars": (1, 8, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, umbral_debilidad, hold_bars, stop_atr):
    atr = _atr(df, atr_n)
    atr_prev = atr.shift(1)
    close_prev = df["close"].shift(1)

    weakness = (close_prev - df["close"]) / atr_prev
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["weakness"] = weakness
    out["close_pos"] = close_pos
    return out


def generate_signals(df, atr_n, umbral_debilidad, hold_bars, stop_atr):
    ind = indicators(df, atr_n, umbral_debilidad, hold_bars, stop_atr)

    idx = df.index
    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    dates = idx.normalize() if hasattr(idx, "normalize") else pd.Series(idx).dt.normalize()
    dates = pd.Series(dates, index=idx)
    day_id = dates.ne(dates.shift(1)).cumsum()

    # Barra que corresponde al cierre de la sesión (última barra de cada día)
    is_last_of_day = day_id.ne(day_id.shift(-1).fillna(day_id.iloc[-1] + 1))

    weak_condition = (ind["weakness"] > umbral_debilidad) & (ind["close_pos"] < 0.33)
    entry_bar_mask = is_last_of_day & weak_condition

    valid_atr = ind["atr_prev"].notna()
    entry_bar_mask = entry_bar_mask & valid_atr

    day_ids_arr = day_id.to_numpy()
    entry_positions = np.where(entry_bar_mask.to_numpy())[0]

    # localizar inicio de cada día (posiciones donde comienza un nuevo dia_id)
    day_start_pos = {}
    for pos in range(n):
        d = day_ids_arr[pos]
        if d not in day_start_pos:
            day_start_pos[d] = pos

    unique_days_sorted = sorted(day_start_pos.keys())
    day_to_rank = {d: i for i, d in enumerate(unique_days_sorted)}

    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()
    atr_prev_arr = ind["atr_prev"].to_numpy()

    for pos in entry_positions:
        current_day = day_ids_arr[pos]
        rank = day_to_rank[current_day]
        if rank + 1 >= len(unique_days_sorted):
            continue  # no hay sesion siguiente
        next_day = unique_days_sorted[rank + 1]
        next_day_start = day_start_pos[next_day]

        entry_pos = pos  # entramos al cierre de esta barra
        target_exit_pos = next_day_start + (hold_bars - 1)

        # limite del dia siguiente: no cruzar a otro dia mas alla de la sesion siguiente
        rank_next = day_to_rank[next_day]
        if rank_next + 1 < len(unique_days_sorted):
            day_after_next_start = day_start_pos[unique_days_sorted[rank_next + 1]]
        else:
            day_after_next_start = n

        if target_exit_pos >= day_after_next_start:
            target_exit_pos = day_after_next_start - 1
        if target_exit_pos >= n:
            target_exit_pos = n - 1
        if target_exit_pos < next_day_start:
            continue

        entries.iloc[entry_pos] = True

        entry_price = close_arr[entry_pos]
        atr_ref = atr_prev_arr[entry_pos]
        stop_level = entry_price - stop_atr * atr_ref if not np.isnan(atr_ref) else -np.inf

        exit_pos = target_exit_pos
        # buscar stop de proteccion en barras entre next_day_start y target_exit_pos (inclusive)
        for p in range(next_day_start, target_exit_pos + 1):
            if low_arr[p] <= stop_level:
                exit_pos = p
                break

        exits.iloc[exit_pos] = True

    return entries, exits