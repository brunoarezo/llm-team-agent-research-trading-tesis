import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_bajo": (0.3, 0.7, "float"),   # posicion del cierre semanal previo dentro de su rango
    "ma_filtro": (4, 20, "int"),          # SMA de cierres semanales (filtro de tendencia)
    "hold_bars": (4, 24, "int"),          # barras de 4h que se mantiene la posicion (~lunes-martes)
}


def _week_id(index):
    iso = index.isocalendar()
    return (iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)).values


def indicators(df, umbral_bajo, ma_filtro, hold_bars):
    week_id = pd.Series(_week_id(df.index), index=df.index, name="week_id")

    # Resumen por semana calendario: solo agrega datos DENTRO de cada semana,
    # ninguna barra usa datos de otra semana en este paso.
    weekly = df.groupby(week_id).agg(
        w_high=("high", "max"),
        w_low=("low", "min"),
        w_close=("close", "last"),
    ).sort_index()

    weekly["w_pos"] = (weekly["w_close"] - weekly["w_low"]) / (weekly["w_high"] - weekly["w_low"])
    weekly["w_sma"] = weekly["w_close"].rolling(ma_filtro, min_periods=ma_filtro).mean()

    # Se desplaza una semana: la fila "actual" pasa a contener los datos de la
    # semana YA CERRADA anterior. Como cada semana w-1 termino por completo
    # antes de que empezara la semana w, mapear esto a todas las barras de la
    # semana w es causal (cero look-ahead).
    weekly_prev = weekly.shift(1)

    prev_pos = week_id.map(weekly_prev["w_pos"])
    prev_close = week_id.map(weekly_prev["w_close"])
    prev_sma = week_id.map(weekly_prev["w_sma"])
    prev_low = week_id.map(weekly_prev["w_low"])
    prev_high = week_id.map(weekly_prev["w_high"])

    is_new_week = (week_id != week_id.shift(1))

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id.values
    out["is_new_week"] = is_new_week.values
    out["prev_week_pos"] = prev_pos.values
    out["prev_week_close"] = prev_close.values
    out["prev_week_sma"] = prev_sma.values
    out["prev_week_low"] = prev_low.values
    out["prev_week_high"] = prev_high.values
    return out


def generate_signals(df, umbral_bajo, ma_filtro, hold_bars):
    ind = indicators(df, umbral_bajo, ma_filtro, hold_bars)

    is_new_week = ind["is_new_week"].astype(bool)
    cond_rango_bajo = ind["prev_week_pos"] < umbral_bajo
    cond_tendencia = ind["prev_week_close"] > ind["prev_week_sma"]

    entries = (is_new_week & cond_rango_bajo & cond_tendencia).fillna(False).astype(bool)

    n = len(df)
    low = df["low"].to_numpy()
    prev_low_arr = ind["prev_week_low"].to_numpy()

    exits = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        stop_level = prev_low_arr[i]
        end = min(i + hold_bars, n - 1)
        exit_pos = end
        for j in range(i + 1, end + 1):
            if not np.isnan(stop_level) and low[j] < stop_level:
                exit_pos = j
                break
        exits[exit_pos] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits