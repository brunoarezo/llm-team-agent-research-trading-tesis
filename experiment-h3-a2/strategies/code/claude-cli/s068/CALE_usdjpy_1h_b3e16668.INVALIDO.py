import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (0, 23, "int"),          # hora del servidor donde arranca la ventana de entrada del lunes
    "thr": (-0.05, 0.02, "float"),    # umbral de retorno semanal previo (negativo => semana débil)
    "ma_n": (5, 60, "int"),           # periodo de la media móvil de tendencia
    "hold_bars": (5, 60, "int"),      # barras de mantenimiento de la posición
    "k": (3, 30, "int"),              # barras previas a la entrada usadas para el nivel de stop
}


def indicators(df, h_ini, thr, ma_n, hold_bars, k):
    idx = df.index

    # Identificador de semana ISO (año*100 + semana). No usa información de la
    # semana en curso: se construye solo con la etiqueta calendario de cada barra.
    week_id_vals = idx.strftime("%G%V").astype(int)
    week_id = pd.Series(week_id_vals, index=idx)

    # Cierre de cada semana usando SOLO las barras de esa misma semana
    # (hecho autocontenido de la semana, no se mezcla con otras semanas).
    weekly_close = df.groupby(week_id)["close"].last()

    # Retorno de la semana previa respecto a la anterior a esa, indexado por
    # semana. Para la semana W usa cierres de W-1 y W-2: ambas ya están
    # totalmente cerradas antes de que empiece la semana W, así que este
    # valor es conocido de antemano para CUALQUIER barra de la semana W,
    # incluida la primera del lunes. No hay información futura involucrada.
    prev_week_close = weekly_close.shift(1)
    prev2_week_close = weekly_close.shift(2)
    weekly_return_by_week = prev_week_close / prev2_week_close - 1.0

    weekly_return = week_id.map(weekly_return_by_week)
    weekly_return.index = idx

    # Media móvil de tendencia (solo mira hacia atrás).
    sma = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    # Mínimo de los últimos k mínimos (solo mira hacia atrás); en
    # generate_signals se desplaza una barra extra para que, evaluado en la
    # barra de entrada, represente el mínimo de las k barras PREVIAS a ella.
    low_min_k = df["low"].rolling(k, min_periods=k).min()

    out = pd.DataFrame(index=idx)
    out["week_id"] = week_id.values
    out["weekly_return"] = weekly_return.values
    out["sma"] = sma.values
    out["low_min_k"] = low_min_k.values
    return out


def generate_signals(df, h_ini, thr, ma_n, hold_bars, k):
    ind = indicators(df, h_ini, thr, ma_n, hold_bars, k)
    idx = df.index
    n = len(df)
    close = df["close"]

    weekday = idx.weekday
    hour = idx.hour

    is_monday_window = (weekday == 0) & (hour == h_ini)

    # weekly_return ya es causal en sí mismo (se calcula con semanas ya
    # cerradas, ver indicators), no requiere shift adicional.
    weekly_return = ind["weekly_return"]
    weekly_cond = weekly_return < thr

    # Filtro de tendencia evaluado en la barra ya cerrada previa a la
    # entrada, tal como pide la especificación.
    close_prev = close.shift(1)
    sma_prev = ind["sma"].shift(1)
    trend_ok = close_prev > sma_prev

    entries_raw = is_monday_window & weekly_cond & trend_ok

    # Nivel de stop = mínimo de las k barras estrictamente previas a la
    # barra de entrada (rolling min ya mirado hacia atrás + 1 shift extra
    # para excluir la propia barra de entrada).
    stop_level = ind["low_min_k"].shift(1)

    valid = (
        entries_raw.values
        & ~pd.isna(weekly_return.values)
        & ~pd.isna(sma_prev.values)
        & ~pd.isna(stop_level.values)
    )
    entry_positions = np.where(valid)[0]

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_vals = close.values
    stop_vals = stop_level.values

    in_position_until = -1
    for pos in entry_positions:
        if pos <= in_position_until:
            continue  # ya estamos dentro de una posición abierta, no reentrar

        entries.iloc[pos] = True
        level = stop_vals[pos]
        exit_pos = min(pos + hold_bars, n - 1)

        stop_hit = None
        for j in range(pos + 1, exit_pos + 1):
            if close_vals[j] < level:
                stop_hit = j
                break

        final_exit = stop_hit if stop_hit is not None else exit_pos
        exits.iloc[final_exit] = True
        in_position_until = final_exit

    return entries, exits