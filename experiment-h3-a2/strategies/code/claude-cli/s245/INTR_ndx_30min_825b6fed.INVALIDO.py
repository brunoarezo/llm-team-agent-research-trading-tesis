import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (6, 9, "int"),
    "ventana_barras": (2, 6, "int"),
    "umbral": (0.5, 3.0, "float"),
    "atr_n": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def _window_start_mask(idx, h_ini):
    return (idx.hour == h_ini) & (idx.minute == 0)


def indicators(df, h_ini, ventana_barras, umbral, atr_n, hold_bars):
    idx = df.index
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Referencia: cierre de la barra previa al inicio de la ventana europea
    is_window_start = _window_start_mask(idx, h_ini)
    ref_close = close.shift(1).where(is_window_start)
    ref_close = ref_close.ffill()

    # marca del día para saber si estamos dentro de la ventana [h_ini, h_ini+ventana)
    hour_frac = idx.hour + idx.minute / 60.0
    h_fin = h_ini + ventana_barras * 0.5
    in_window = (hour_frac >= h_ini) & (hour_frac < h_fin)

    # retorno acumulado desde el cierre previo a la ventana, solo válido dentro de ventana
    cum_ret = (close - ref_close) / ref_close
    cum_ret = cum_ret.where(in_window)

    # proxy de ATR diario usando barras de 30min (rango high-low)
    tr = (high - low)
    atr_proxy = tr.rolling(atr_n, min_periods=atr_n).mean()

    # actividad de tics proxy: volumen de la barra vs media de las últimas 20 barras
    # a la misma hora del día (mismo slot horario)
    time_key = idx.hour * 100 + idx.minute
    vol_series = df["volume"]
    # agrupamos por slot horario y calculamos media móvil de 20 observaciones de ese slot
    vol_avg_same_hour = pd.Series(index=idx, dtype=float)
    tmp = pd.DataFrame({"vol": vol_series, "tk": time_key}, index=idx)
    for tk, g in tmp.groupby("tk"):
        avg = g["vol"].shift(1).rolling(20, min_periods=5).mean()
        vol_avg_same_hour.loc[g.index] = avg

    activity_ratio = vol_series / vol_avg_same_hour

    out = pd.DataFrame(index=idx)
    out["ref_close"] = ref_close
    out["cum_ret"] = cum_ret
    out["atr_proxy"] = atr_proxy
    out["activity_ratio"] = activity_ratio
    out["in_window"] = in_window.astype(int)
    return out


def generate_signals(df, h_ini, ventana_barras, umbral, atr_n, hold_bars):
    ind = indicators(df, h_ini, ventana_barras, umbral, atr_n, hold_bars)
    idx = df.index
    close = df["close"]

    cum_ret = ind["cum_ret"]
    atr_proxy = ind["atr_proxy"]
    activity_ratio = ind["activity_ratio"]
    in_window = ind["in_window"].astype(bool)
    ref_close = ind["ref_close"]

    # ATR relativo (proxy de ATR diario en términos de retorno)
    atr_rel = atr_proxy / close.shift(1)

    act_min = 1.5  # umbral fijo de confirmación de actividad forzada (no es parámetro libre)

    raw_condition = (
        in_window
        & (cum_ret < -umbral * atr_rel)
        & (activity_ratio > act_min)
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    day_key = idx.normalize()
    entered_today = {}

    entry_bar_pos = {}
    n = len(idx)

    last_entry_i = None
    bars_since_entry = None

    for i in range(n):
        day = day_key[i]

        # gestionar salida si hay posición abierta
        if last_entry_i is not None:
            bars_since_entry += 1
            recovered = cum_ret.iloc[i] >= 0 if not pd.isna(cum_ret.iloc[i]) else False
            if bars_since_entry >= hold_bars or recovered:
                exits.iloc[i] = True
                last_entry_i = None
                bars_since_entry = None

        # evaluar entrada solo si no hay posición abierta y no se entró hoy
        if last_entry_i is None and raw_condition.iloc[i] and not entered_today.get(day, False):
            entries.iloc[i] = True
            entered_today[day] = True
            last_entry_i = i
            bars_since_entry = 0

    # asegurar que no se solapen entrada y salida en la misma barra por construcción
    exits = exits & ~entries

    return entries, exits