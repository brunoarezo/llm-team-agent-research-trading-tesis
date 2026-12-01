import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "umbral_ret": (0.1, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (4, 72, "int"),
    "tp_mult": (0.3, 3.0, "float"),
}


def _weekly_anchors(df, n_atr):
    """Calcula, de forma causal, el cierre del viernes previo, el cierre y
    el mínimo del martes de la semana en curso, replicados en cada barra
    horaria. Usa solo información de días calendario ya cerrados."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    daily_close = close.resample("1D").last()
    daily_low = low.resample("1D").min()

    friday_series = daily_close.where(daily_close.index.dayofweek == 4).ffill()
    tuesday_close_series = daily_close.where(daily_close.index.dayofweek == 1).ffill()
    tuesday_low_series = daily_low.where(daily_low.index.dayofweek == 1).ffill()

    idx_date = df.index.normalize()
    friday_close = pd.Series(
        friday_series.reindex(idx_date).values, index=df.index
    )
    tuesday_close = pd.Series(
        tuesday_close_series.reindex(idx_date).values, index=df.index
    )
    tuesday_low = pd.Series(
        tuesday_low_series.reindex(idx_date).values, index=df.index
    )

    return atr, friday_close, tuesday_close, tuesday_low


def indicators(df, hora_entrada, umbral_ret, n_atr, hold_bars, tp_mult):
    atr, friday_close, tuesday_close, tuesday_low = _weekly_anchors(df, n_atr)

    atr_safe = atr.replace(0.0, np.nan)
    ret_atr = (tuesday_close - friday_close) / atr_safe

    tp_level = tuesday_close + tp_mult * atr
    entry_hour_flag = (df.index.hour == hora_entrada).astype(int)
    wednesday_flag = (df.index.dayofweek == 2).astype(int)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["friday_close"] = friday_close
    out["tuesday_close"] = tuesday_close
    out["tuesday_low"] = tuesday_low
    out["ret_atr"] = ret_atr
    out["tp_level"] = tp_level
    out["entry_hour_flag"] = entry_hour_flag
    out["wednesday_flag"] = wednesday_flag
    # hold_bars no genera un valor continuo propio: define el horizonte
    # temporal de salida usado en generate_signals.
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, hora_entrada, umbral_ret, n_atr, hold_bars, tp_mult):
    ind = indicators(df, hora_entrada, umbral_ret, n_atr, hold_bars, tp_mult)

    day_of_week = df.index.dayofweek
    hour = df.index.hour

    entry_mask = (
        (day_of_week == 2)
        & (hour == hora_entrada)
        & ind["ret_atr"].notna()
        & (ind["ret_atr"] < -umbral_ret)
    )

    n = len(df)
    close_arr = df["close"].to_numpy()
    tp_arr = ind["tp_level"].to_numpy()
    stop_arr = ind["tuesday_low"].to_numpy()

    entries_arr = entry_mask.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    entry_positions = np.where(entries_arr)[0]
    for pos in entry_positions:
        if np.isnan(tp_arr[pos]) or np.isnan(stop_arr[pos]):
            # Nivel de referencia inválido (arranque de la serie): sin salida
            # lógica definible, se descarta la entrada.
            entries_arr[pos] = False
            continue

        tp_level_entry = tp_arr[pos]
        stop_level_entry = stop_arr[pos]

        time_exit_pos = min(pos + hold_bars, n - 1)
        exit_pos = time_exit_pos

        for j in range(pos + 1, time_exit_pos + 1):
            if close_arr[j] > tp_level_entry or close_arr[j] < stop_level_entry:
                exit_pos = j
                break

        exits_arr[exit_pos] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits