import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "umbral_debilidad": (-0.006, 0.0, "float"),
    "hold_bars": (3, 12, "int"),
    "stop_rel": (0.004, 0.02, "float"),
}


def indicators(df, dia_entrada, umbral_debilidad, hold_bars, stop_rel):
    dow = df.index.dayofweek
    close = df["close"]

    # Última barra cerrada de cada día calendario (marca de fin de día).
    day_id = pd.Series(dow, index=df.index).copy()
    # Usamos el índice de fecha normalizado como agrupador de día.
    date_only = pd.Series(df.index.date, index=df.index)
    is_last_bar_of_day = date_only != date_only.shift(-1)
    # shift(-1) mira hacia adelante solo para detectar el cambio de día,
    # pero el valor de cierre usado es el de la barra actual (ya cerrada).
    # Para evitar cualquier matiz de look-ahead, reconstruimos sin shift(-1):
    is_last_bar_of_day = date_only.ne(date_only.shift(1).reindex(date_only.index))
    # Lo anterior detecta el PRIMER bar de un día nuevo, no el último.
    # Reconstrucción correcta y explícita a continuación.

    first_bar_of_day = date_only != date_only.shift(1)
    # El cierre de la última barra de cada día = el cierre inmediatamente
    # anterior al primer bar del día siguiente. Lo capturamos propagando
    # hacia adelante el último close válido de cada día mediante un
    # desplazamiento basado solo en información pasada: al llegar al primer
    # bar de un día nuevo, el close de la barra anterior (ya conocida) es el
    # cierre final del día previo.
    close_prev_bar = close.shift(1)
    last_close_of_prev_day = close_prev_bar.where(first_bar_of_day)
    last_close_of_prev_day = last_close_of_prev_day.ffill()

    # Retorno del día previo cerrado: comparamos el último close de un día
    # contra el último close del día anterior a ese. Para esto necesitamos
    # el valor de last_close_of_prev_day actualizado SOLO una vez que el día
    # ya terminó, es decir, en el primer bar del día siguiente (información
    # ya disponible, ya cerrada).
    # Serie de "último close de día completado", actualizada únicamente en
    # los primeros bars de cada nuevo día (momento en que el día anterior
    # ya cerró del todo).
    last_closed_day_close = last_close_of_prev_day.copy()
    # El retorno del día previo ya cerrado = (último close día N-1) /
    # (último close día N-2) - 1, propagado y disponible desde el primer
    # bar del día N en adelante.
    prev_day_return = last_closed_day_close.pct_change()
    prev_day_return = prev_day_return.ffill()

    dow_series = pd.Series(dow, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow_series
    out["last_closed_day_close"] = last_closed_day_close
    out["prev_day_return"] = prev_day_return
    out["first_bar_of_day"] = first_bar_of_day.astype(int)
    out["dia_entrada_match"] = (dow_series == dia_entrada).astype(int)
    out["weak_prev_day"] = (prev_day_return <= umbral_debilidad).astype(int)
    return out


def generate_signals(df, dia_entrada, umbral_debilidad, hold_bars, stop_rel):
    ind = indicators(df, dia_entrada, umbral_debilidad, hold_bars, stop_rel)
    n = len(df)

    dow_series = ind["dow"]
    prev_day_return = ind["prev_day_return"]

    is_target_day = dow_series == dia_entrada
    is_weak_prev = prev_day_return <= umbral_debilidad
    # Solo la PRIMERA barra del día objetivo dispara la entrada (una vez por día).
    is_first_bar_of_day = ind["first_bar_of_day"].astype(bool)

    raw_entry = is_target_day & is_weak_prev & is_first_bar_of_day
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"]
    close = df["close"]

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    entry_flags = raw_entry.to_numpy()
    low_vals = low.to_numpy()
    close_vals = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_flags[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            drawdown = (low_vals[i] / entry_price) - 1.0
            stop_hit = drawdown <= -stop_rel
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits