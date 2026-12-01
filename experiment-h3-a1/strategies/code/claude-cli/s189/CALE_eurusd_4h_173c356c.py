import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "week_offset": (0, 3, "int"),
    "hold_bars": (3, 12, "int"),
    "take_atr": (1.0, 5.0, "float"),
    "n_atr": (5, 30, "int"),
}


def _week_start_flags(df):
    # Detecta el primer día de negociación de cada semana: la barra cuyo
    # día de la semana es menor o igual al de la barra previa (nuevo ciclo
    # semanal), o la primera barra tras un salto de más de 24h en el índice.
    idx = df.index
    dow = idx.dayofweek.to_numpy()
    prev_dow = np.roll(dow, 1)
    prev_dow[0] = -1
    gap_hours = np.zeros(len(idx))
    if len(idx) > 1:
        deltas = (idx[1:] - idx[:-1]).total_seconds() / 3600.0
        gap_hours[1:] = deltas
    new_week_by_dow = dow < prev_dow
    new_week_by_gap = gap_hours > 24.0
    new_week_by_gap[0] = False
    is_week_start = new_week_by_dow | new_week_by_gap
    is_week_start[0] = True
    return pd.Series(is_week_start, index=idx)


def indicators(df, week_offset, hold_bars, take_atr, n_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    week_start = _week_start_flags(df)
    week_id = week_start.cumsum()

    # Retorno de la última barra completada antes del cambio de semana
    # (aprox. "última barra del viernes previo"): usa el close previo a la
    # barra de arranque de cada semana, comparado con el close anterior a ese.
    prev_close = close.shift(1)
    last_bar_return = (close - prev_close) / prev_close

    # Retorno de la semana previa completa: close al final de la semana
    # anterior (barra justo antes de este arranque) vs close al final de la
    # semana anterior a esa (primer cierre disponible de la semana N-1 hasta
    # el último cierre de la semana N-1). Se aproxima con el primer y último
    # close observados dentro de cada grupo de semana, calculados de forma
    # expansiva (sin mirar al futuro): se usa el close al cierre de la
    # semana anterior comparado con el close al cierre de dos semanas atrás.
    # Para ello se toma, para cada barra, el último close de la semana
    # anterior a la actual (shift a nivel de grupo).
    last_close_of_group = close.groupby(week_id).transform("last")
    # last_close_of_group usa el último valor del grupo actual, lo cual en
    # tiempo real solo está disponible al cerrar la semana; para evitar
    # look-ahead, se desplaza a nivel de semana: se calcula el cierre final
    # de cada semana ya completada y se propaga hacia la semana siguiente
    # mediante shift de grupo (implementado abajo con map por week_id-1).
    week_last_close = close.groupby(week_id).last()
    week_first_close = close.groupby(week_id).first()
    # Cierre final de la semana anterior, visible desde el inicio de la
    # semana actual (dato ya conocido, no futuro).
    prev_week_last_close = week_id.map(lambda w: week_last_close.get(w - 1, np.nan))
    prev_week_first_close = week_id.map(lambda w: week_first_close.get(w - 1, np.nan))
    prev_week_return = (prev_week_last_close - prev_week_first_close) / prev_week_first_close

    tr = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id
    out["is_week_start"] = week_start.astype(int)
    out["last_bar_return"] = last_bar_return
    out["prev_week_return"] = prev_week_return
    out["atr"] = atr
    return out


def generate_signals(df, week_offset, hold_bars, take_atr, n_atr):
    close = df["close"]
    n = len(df)

    ind = indicators(df, week_offset, hold_bars, take_atr, n_atr)
    week_id = ind["week_id"]
    is_week_start = ind["is_week_start"].astype(bool)

    # Posición del bloque de arranque semanal (offset de barras desde el
    # primer día operable de la semana).
    pos_in_week = np.zeros(n, dtype=int)
    counter = 0
    prev_week = None
    week_id_vals = week_id.to_numpy()
    for i in range(n):
        w = week_id_vals[i]
        if w != prev_week:
            counter = 0
            prev_week = w
        pos_in_week[i] = counter
        counter += 1

    entry_slot = pos_in_week == week_offset

    quality_filter = (ind["last_bar_return"] < 0) | (ind["prev_week_return"] < 0)
    quality_filter = quality_filter.fillna(False)

    entries = pd.Series(entry_slot, index=df.index) & quality_filter
    entries = entries.fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cum_return = (close_arr[i] - entry_price) / entry_price
            atr_ref = atr_arr[entry_idx]
            take_hit = False
            if not math.isnan(atr_ref) and entry_price != 0:
                take_hit = cum_return >= take_atr * (atr_ref / entry_price)
            time_hit = bars_held >= hold_bars
            if take_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                # Permitir posible nueva entrada en la misma barra de salida
                # solo si no coincide con la de cierre (se evita reentrada
                # inmediata en la misma barra).
                continue
        else:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]

    # Si queda una posición abierta al final de la serie, no se fuerza
    # cierre artificial (queda a criterio del motor de backtest).
    exits = pd.Series(exits_arr, index=df.index)

    # Evitar entradas en barras donde ya hay una salida simultánea generada
    # por la lógica anterior no aplica aquí porque entries ya excluye barras
    # sin condición de arranque semanal + filtro de calidad.
    return entries, exits