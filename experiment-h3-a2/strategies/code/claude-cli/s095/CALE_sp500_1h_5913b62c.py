import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (3, 40, "int"),
    "retorno_umbral": (-0.02, 0.02, "float"),
}


def _week_key(df):
    iso = df.index.isocalendar()
    return iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)


def _base_series(df, ma_n):
    """Componentes continuos, calculados solo con información hasta la barra actual."""
    close = df["close"]
    open_ = df["open"]

    wk = _week_key(df)

    # Media móvil y máximo móvil previo a la barra actual (estrictamente causales).
    ma_close = close.rolling(ma_n, min_periods=ma_n).mean()
    roll_max_prev = close.rolling(ma_n, min_periods=ma_n).max().shift(1)

    # Marca del primer día de calendario con datos dentro de cada semana ISO.
    day = pd.Series(df.index.normalize(), index=df.index)
    min_day_week = day.groupby(wk).transform("min")
    is_week_start = (day == min_day_week).astype(float)

    # Retorno de la semana natural anterior YA cerrada (open->close de esa semana),
    # desplazado una semana completa antes de mapearlo de vuelta a las barras.
    weekly = pd.DataFrame({"open": open_, "close": close, "wk": wk})
    weekly_agg = weekly.groupby("wk").agg(week_open=("open", "first"),
                                           week_close=("close", "last"))
    weekly_agg["week_return"] = weekly_agg["week_close"] / weekly_agg["week_open"] - 1.0
    weekly_agg["prev_week_return"] = weekly_agg["week_return"].shift(1)
    weekly_return_prev = wk.map(weekly_agg["prev_week_return"])
    weekly_return_prev.index = df.index

    return ma_close, roll_max_prev, is_week_start, weekly_return_prev


def indicators(df, hora_entrada, ma_n, hold_bars, retorno_umbral):
    ma_close, roll_max_prev, is_week_start, weekly_return_prev = _base_series(df, ma_n)

    out = pd.DataFrame(index=df.index)
    out["ma_close"] = ma_close
    out["roll_max_prev"] = roll_max_prev
    out["is_week_start"] = is_week_start
    out["weekly_return_prev"] = weekly_return_prev
    out["hour"] = df.index.hour.astype(float)
    return out


def generate_signals(df, hora_entrada, ma_n, hold_bars, retorno_umbral):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ma_close, roll_max_prev, is_week_start, weekly_return_prev = _base_series(df, ma_n)
    close = df["close"].to_numpy()

    hour_match = (df.index.hour.to_numpy() == hora_entrada)
    week_start = (is_week_start.to_numpy() > 0.5)

    below_ma = (df["close"] < ma_close).fillna(False).to_numpy()
    weak_prev_week = (weekly_return_prev < retorno_umbral).fillna(False).to_numpy()
    trigger_cond = below_ma | weak_prev_week

    candidate_mask = week_start & hour_match & trigger_cond
    candidate_idx = np.where(candidate_mask)[0]

    roll_max_prev_arr = roll_max_prev.to_numpy()

    busy_until = -1
    for idx in candidate_idx:
        if idx <= busy_until:
            continue  # ya hay una posición abierta, no se solapan entradas

        entries.iloc[idx] = True
        threshold = roll_max_prev_arr[idx]

        max_exit_idx = min(idx + hold_bars, n - 1)
        exit_idx = max_exit_idx
        for j in range(idx + 1, max_exit_idx + 1):
            if not np.isnan(threshold) and close[j] > threshold:
                exit_idx = j
                break

        exits.iloc[exit_idx] = True
        busy_until = exit_idx

    return entries, exits