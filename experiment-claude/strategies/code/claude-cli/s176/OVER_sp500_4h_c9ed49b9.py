import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (2, 20, "int"),
    "ret_stop": (0.01, 0.10, "float"),
    "range_pct": (0.15, 0.50, "float"),
}


def _weekly_context(df):
    """Construye, de forma estrictamente causal, el contexto semanal:
    - is_last_bar_of_week: depende ÚNICAMENTE de la marca temporal de la
      propia barra (día de la semana + hora). No compara con la barra
      siguiente ni con ninguna otra fila, así que nunca puede depender de
      información que todavía no existe.
    - week_return_so_far / range_pos_so_far: usan solo el cierre de la
      semana ANTERIOR (ya cerrada) y agregados "hasta el momento" (expanding)
      dentro de la semana en curso, que en la última barra de la semana
      coinciden exactamente con el cierre/rango finales de esa semana.
    """
    idx = df.index
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Semana a la que pertenece cada barra: función determinista de SU
    # PROPIA fecha (no mira ninguna otra fila).
    week_id = pd.Series(idx.to_period("W-FRI").astype(str), index=idx)

    # Fase de la rejilla de 4h inferida a partir de la PRIMERA barra del
    # histórico: es una constante siempre anterior (o igual) a cualquier
    # barra del dataframe, nunca información futura.
    step_hours = 4
    first_hour = idx[0].hour
    last_hour_of_day = (first_hour - step_hours) % 24

    # "Última barra de la semana" (viernes, última barra de 4h del día):
    # se decide solo con el día de la semana y la hora de LA PROPIA barra.
    is_last_bar_of_week = pd.Series(
        (idx.weekday == 4) & (idx.hour == last_hour_of_day), index=idx
    )

    # Máximo/mínimo de la semana "hasta el momento": expanding (trailing,
    # causal) dentro de cada grupo semanal. En la última barra de la semana
    # esto es exactamente el máximo/mínimo de toda la semana, sin haber
    # mirado ninguna barra futura para llegar ahí.
    week_high_so_far = high.groupby(week_id).transform(lambda s: s.expanding().max())
    week_low_so_far = low.groupby(week_id).transform(lambda s: s.expanding().min())

    # Cierre final de cada semana YA COMPLETADA, desplazado una posición en
    # el eje de semanas (no en el eje de barras): weekly_final_close_prev
    # para la semana W contiene el cierre de la semana W-1, que a estas
    # alturas es pasado puro.
    weekly_final_close = close.groupby(week_id).agg("last")
    weekly_final_close_prev = weekly_final_close.shift(1)
    prev_week_close = week_id.map(weekly_final_close_prev)

    week_return_so_far = close / prev_week_close - 1.0
    rng = (week_high_so_far - week_low_so_far).replace(0.0, np.nan)
    range_pos_so_far = (close - week_low_so_far) / rng

    return is_last_bar_of_week, week_return_so_far, range_pos_so_far


def indicators(df, hold_bars, ret_stop, range_pct):
    is_last_bar_of_week, week_return_so_far, range_pos_so_far = _weekly_context(df)

    out = pd.DataFrame(index=df.index)
    out["week_return_so_far"] = week_return_so_far
    out["range_pos_so_far"] = range_pos_so_far
    out["is_last_bar_of_week"] = is_last_bar_of_week.astype(float)
    return out


def generate_signals(df, hold_bars, ret_stop, range_pct):
    is_last_bar_of_week, week_return_so_far, range_pos_so_far = _weekly_context(df)

    entry_condition = (
        is_last_bar_of_week
        & (week_return_so_far < 0.0)
        & (range_pos_so_far < range_pct)
        & week_return_so_far.notna()
        & range_pos_so_far.notna()
    )

    close = df["close"].to_numpy()
    cond = entry_condition.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if cond[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i
            continue

        bars_since_entry = i - entry_idx
        stop_hit = close[i] <= entry_price * (1.0 - ret_stop)
        time_hit = bars_since_entry >= hold_bars
        if stop_hit or time_hit:
            exits[i] = True
            in_position = False
            entry_price = np.nan
            entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits