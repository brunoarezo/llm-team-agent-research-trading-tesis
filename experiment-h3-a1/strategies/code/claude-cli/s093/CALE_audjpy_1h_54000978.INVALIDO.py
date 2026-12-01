import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_umbral": (0.05, 0.30, "float"),
    "hold_bars": (4, 20, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _week_start_mask(index):
    # True en la primera barra de cada semana (día hábil distinto al del bar anterior
    # y ese día es lunes, o el primer día hábil tras el fin de semana).
    days = index.to_series().dt.day
    weekdays = index.to_series().dt.weekday  # lunes=0
    prev_weekdays = weekdays.shift(1)
    # Nueva sesión de día (cambio de fecha respecto a la barra anterior)
    dates = index.to_series().dt.date
    prev_dates = dates.shift(1)
    new_day = dates != prev_dates
    # Consideramos "inicio de semana" cuando el día es lunes (0) o cuando,
    # tras un salto de varios días (fin de semana), el weekday anterior es viernes (4)
    # o anterior, y el actual es distinto de lunes solo si hubo salto de calendario >1 dia.
    is_monday = weekdays == 0
    return (new_day & is_monday).fillna(False)


def indicators(df, gap_umbral, hold_bars, stop_atr, atr_n):
    idx = df.index
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    is_week_open = _week_start_mask(idx)

    # Cierre del último viernes: el close de la barra inmediatamente anterior
    # a la primera barra de la semana (viene de barras ya cerradas).
    prev_close = close.shift(1)
    friday_close = prev_close.where(is_week_open)
    friday_close = friday_close.ffill()

    # Gap de reapertura: solo tiene sentido en la barra de apertura de semana,
    # se calcula con el open de esa barra (ya materializada) vs el cierre previo.
    gap = (open_ / prev_close) - 1.0
    gap_at_open = gap.where(is_week_open)

    # ATR (Average True Range) sobre barras ya cerradas
    prev_close_full = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close_full).abs()
    tr3 = (low - prev_close_full).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=idx)
    out["is_week_open"] = is_week_open.astype(int)
    out["gap_at_open"] = gap_at_open
    out["friday_close"] = friday_close
    out["atr"] = atr
    out["close_below_friday"] = (close < friday_close).astype(int)
    return out


def generate_signals(df, gap_umbral, hold_bars, stop_atr, atr_n):
    idx = df.index
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, gap_umbral, hold_bars, stop_atr, atr_n)
    is_week_open = ind["is_week_open"].astype(bool)
    gap_at_open = ind["gap_at_open"]
    friday_close = ind["friday_close"]
    atr = ind["atr"]

    n = len(idx)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    gap_thr = -abs(gap_umbral) / 100.0

    # Condición de entrada: barra de apertura de semana, gap adverso suficiente,
    # y el cierre de esa misma barra ya materializada sigue por debajo del cierre del viernes.
    entry_condition = (
        is_week_open
        & (gap_at_open < gap_thr)
        & (close < friday_close)
        & atr.notna()
    )

    entry_positions = np.flatnonzero(entry_condition.to_numpy())

    in_position = False
    exit_idx = -1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    close_np = close.to_numpy()
    low_np = low.to_numpy()
    friday_close_np = friday_close.to_numpy()
    atr_np = atr.to_numpy()

    for i in entry_positions:
        if in_position and i < exit_idx:
            # Ya hay una posición abierta, no se apila
            continue

        entries_arr[i] = True
        in_position = True

        entry_price = close_np[i]
        entry_atr = atr_np[i]
        stop_level = entry_price - stop_atr * entry_atr
        target_level = friday_close_np[i]
        max_hold_idx = min(i + hold_bars, n - 1)

        exit_j = max_hold_idx  # salida por tiempo por defecto
        for j in range(i + 1, max_hold_idx + 1):
            # stop loss: precio (low) cae por debajo del nivel de stop
            if low_np[j] < stop_level:
                exit_j = j
                break
            # objetivo: cierre recupera el cierre del viernes (hueco cerrado)
            if close_np[j] >= target_level:
                exit_j = j
                break

        exits_arr[exit_j] = True
        exit_idx = exit_j
        in_position = False

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits