import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min_atr": (0.0, 1.0, "float"),
    "atr_len": (10, 120, "int"),
    "hold_bars": (2, 30, "int"),
    "require_weak_close": (0, 1, "int"),
}

# Umbral estructural (no optimizado) para distinguir el hueco de reapertura
# semanal de los huecos horarios normales de la serie (1h). El crudo cotiza
# casi continuamente de domingo a viernes; el único salto grande y recurrente
# es el de fin de semana, que supera ampliamente 1h.
_WEEKEND_GAP_HOURS = 20.0


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, gap_min_atr, atr_len, hold_bars, require_weak_close):
    atr_len = int(atr_len)
    hold_bars = int(hold_bars)

    close = df["close"]
    prev_close = close.shift(1)

    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    sma_close = close.rolling(atr_len, min_periods=atr_len).mean()

    # Hueco temporal respecto a la barra previa, usando solo info pasada
    # (el propio índice de la barra actual, sin mirar hacia adelante).
    idx = df.index.to_series(index=df.index)
    dt_hours = idx.diff().dt.total_seconds() / 3600.0

    is_weekly_reopen = (dt_hours >= _WEEKEND_GAP_HOURS).astype(float)

    # ATR y SMA "de la semana previa": el valor ya cerrado antes de la barra
    # de reapertura (shift(1) respecto a sí mismos, evaluados en la barra
    # anterior a la actual).
    atr_prev = atr.shift(1)
    sma_close_prev = sma_close.shift(1)

    gap_dist = prev_close - df["open"]  # positivo si abre por debajo del cierre previo
    gap_dist_in_atr = gap_dist / atr_prev.replace(0, np.nan)

    weak_close_flag = (prev_close < sma_close_prev).astype(float)

    out = pd.DataFrame(
        {
            "dt_hours": dt_hours,
            "is_weekly_reopen": is_weekly_reopen,
            "atr_prev": atr_prev,
            "sma_close_prev": sma_close_prev,
            "prev_close": prev_close,
            "gap_dist": gap_dist,
            "gap_dist_in_atr": gap_dist_in_atr,
            "weak_close_flag": weak_close_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_min_atr, atr_len, hold_bars, require_weak_close):
    atr_len = int(atr_len)
    hold_bars = int(hold_bars)
    require_weak_close = int(require_weak_close)

    ind = indicators(df, gap_min_atr, atr_len, hold_bars, require_weak_close)

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_reopen = ind["is_weekly_reopen"].fillna(0.0).to_numpy() > 0.5
    gap_dist_atr = ind["gap_dist_in_atr"].to_numpy()
    weak_close = ind["weak_close_flag"].fillna(0.0).to_numpy() > 0.5
    prev_close_arr = ind["prev_close"].to_numpy()
    close_arr = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    target_level = np.nan

    for i in range(n):
        reopen_ok = bool(is_reopen[i])
        valid_data = not np.isnan(gap_dist_atr[i]) and not np.isnan(prev_close_arr[i])

        gap_ok = valid_data and (gap_dist_atr[i] >= gap_min_atr)
        weak_ok = (require_weak_close == 0) or (valid_data and weak_close[i])

        if in_position:
            # Salida forzosa: antes de que llegue la nueva barra de reapertura
            # semanal, o al cumplirse hold_bars, o al recuperar el nivel previo.
            force_exit_new_week = reopen_ok  # llega el siguiente salto semanal
            recovered = close_arr[i] >= target_level
            time_exit = bars_since_entry >= hold_bars

            if force_exit_new_week or recovered or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
                target_level = np.nan

        # La entrada se evalúa después de procesar la salida forzosa por
        # llegada de nueva semana, de forma que la misma barra que cierra
        # la operación anterior puede abrir la siguiente.
        if (not in_position) and reopen_ok and gap_ok and weak_ok:
            entries_arr[i] = True
            in_position = True
            bars_since_entry = 0
            target_level = prev_close_arr[i]
        elif in_position:
            bars_since_entry += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits