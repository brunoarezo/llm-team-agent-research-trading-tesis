import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_target": (0, 4, "int"),      # día objetivo: 0=lunes ... 4=viernes
    "n_lookback": (2, 10, "int"),   # nº de días completos usados para el retorno acumulado
    "hold_bars": (1, 8, "int"),     # nº de barras de 4h que se mantiene la posición
}


def _daily_keys(df):
    """Fecha normalizada (solo día) de cada barra, a partir de su propio
    timestamp. No usa ninguna barra futura."""
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        idx = pd.DatetimeIndex(idx)
    return pd.Series(idx.normalize(), index=df.index)


def indicators(df, d_target, n_lookback, hold_bars):
    close = df["close"]
    date_only = _daily_keys(df)

    # Día de la semana de la propia barra: dato conocido en el instante t,
    # no requiere mirar barras futuras.
    weekday = date_only.dt.weekday.astype(float)

    # Primera barra del día: compara la fecha actual con la fecha de la
    # barra ANTERIOR (shift(1), pasado), nunca con la siguiente.
    prev_date = date_only.shift(1)
    is_first_bar_of_day = (date_only != prev_date)
    is_first_bar_of_day.iloc[0] = True
    is_first_bar_of_day = is_first_bar_of_day.astype(float)

    # Cierre de cada día calendario (agregación diaria auxiliar).
    daily_close = close.groupby(date_only).last()
    # Se retrasa un día completo: el valor asignado a la fecha D es el
    # cierre del día D-1, es decir, un dato ya cerrado y disponible antes
    # de que empiece cualquier barra del día D.
    daily_close_completed = daily_close.shift(1)
    # Retorno acumulado de los últimos n_lookback días, calculado solo con
    # cierres diarios ya completados (nunca con el día en curso).
    daily_lookback_return = daily_close_completed.pct_change(n_lookback)

    # Se traslada a resolución intradía: todas las barras de un mismo día
    # reciben el mismo valor, que depende únicamente de días anteriores ya
    # cerrados -> no hay fuga de información futura en ninguna barra.
    lookback_return = date_only.map(daily_lookback_return)

    out = pd.DataFrame(
        {
            "weekday": weekday,
            "is_first_bar_of_day": is_first_bar_of_day,
            "lookback_return": lookback_return,
        },
        index=df.index,
    )
    return out


def generate_signals(df, d_target, n_lookback, hold_bars):
    ind = indicators(df, d_target, n_lookback, hold_bars)
    n = len(df)

    is_first_bar_of_day = ind["is_first_bar_of_day"].fillna(0).astype(bool).to_numpy()
    weekday = ind["weekday"].to_numpy()
    lookback_return = ind["lookback_return"].to_numpy()

    # Condición de entrada evaluada en la primera barra del día objetivo,
    # usando exclusivamente información ya cerrada (día de la semana propio
    # de la barra + retorno de días completados). NaN en lookback_return
    # (arranque de la serie) produce automáticamente False, no True.
    raw_entry = is_first_bar_of_day & (weekday == d_target) & (lookback_return <= 0)

    date_codes = pd.factorize(_daily_keys(df))[0]  # id de día, a partir del propio timestamp

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    entry_day = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            day_over = date_codes[i] != entry_day
            if day_over:
                # El día objetivo ya terminó (lo confirma la propia fecha
                # de la barra actual, no su precio): la salida se marca en
                # la última barra de ese día, que ya quedó cerrada.
                exit_idx = i - 1 if (i - 1) > entry_i else i
                exits[exit_idx] = True
                in_position = False
                entry_i = -1
                entry_day = -1
            elif bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                entry_i = -1
                entry_day = -1

        if not in_position and raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_i = i
            entry_day = date_codes[i]

    # Si queda una posición abierta al final de la serie, se cierra en la
    # última barra disponible (evita posiciones "colgadas").
    if in_position:
        exits[n - 1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits