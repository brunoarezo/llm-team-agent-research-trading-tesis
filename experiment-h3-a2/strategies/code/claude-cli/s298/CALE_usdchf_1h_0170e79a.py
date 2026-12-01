import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 60, "int"),
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (2, 24, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "dias_offset": (0, 3, "int"),
}


def _dias_entrada(dias_offset):
    # Ventana de 2 días del "tramo medio de semana" (0=lunes ... 4=viernes),
    # desplazable dentro de la semana laboral con dias_offset.
    base = [1, 2]  # martes, miercoles
    return sorted({(d + dias_offset) % 5 for d in base})


def indicators(df, trend_n, hora_entrada, hold_bars, stop_atr, dias_offset):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["dow"] = dow
    out["hour"] = hour
    out["above_trend"] = (close > sma_trend).astype(float)
    return out


def generate_signals(df, trend_n, hora_entrada, hold_bars, stop_atr, dias_offset):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    dias_entrada = _dias_entrada(dias_offset)

    dow_prev = pd.Series(df.index.dayofweek, index=df.index).shift(1)
    hour_prev = pd.Series(df.index.hour, index=df.index).shift(1)
    close_prev = close.shift(1)
    sma_prev = sma_trend.shift(1)

    dia_ok = dow_prev.isin(dias_entrada)
    hora_ok = hour_prev == hora_entrada
    trend_ok = close_prev > sma_prev

    entries = (dia_ok & hora_ok & trend_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        atr_at_entry = atr_vals[i]
        if np.isnan(atr_at_entry):
            continue
        stop_level = entry_price - stop_atr * atr_at_entry

        time_exit_idx = i + hold_bars
        exit_idx = None

        limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, limit + 1):
            if close_vals[j] < stop_level:
                exit_idx = j
                break

        if exit_idx is None:
            exit_idx = time_exit_idx if time_exit_idx < n else n - 1

        exits.iloc[exit_idx] = True

    return entries, exits