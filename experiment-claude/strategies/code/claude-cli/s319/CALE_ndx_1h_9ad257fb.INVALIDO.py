import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.001, 0.03, "float"),
    "n_tendencia": (10, 100, "int"),
    "hold_bars": (2, 30, "int"),
}


def indicators(df, umbral_caida, n_tendencia, hold_bars):
    idx = df.index
    day = pd.Series(idx.normalize(), index=idx)

    # Apertura de la sesión (primer bar de cada día) y retorno de la sesión
    # medido barra a barra: close_actual / open_sesion - 1 (solo usa datos
    # ya conocidos hasta la barra actual, nunca futuros).
    session_open = df.groupby(day)["open"].transform("first")
    session_return = df["close"] / session_open - 1.0

    # Última barra de cada día: se detecta contando barras dentro del día
    # (estructura de calendario, no precio futuro) y comparando con el
    # tamaño total del día.
    day_size = df.groupby(day).transform("size")
    day_cumcount = df.groupby(day).cumcount()
    is_last_bar_of_day = (day_cumcount == (day_size - 1)).astype(float)

    # Primer día hábil de cada semana ISO: el día mínimo dentro de cada
    # combinación (año-iso, semana-iso).
    iso = idx.isocalendar()
    week_id = pd.Series(
        iso["year"].astype(str) + "-" + iso["week"].astype(str), index=idx
    )
    first_day_of_week = df.groupby(week_id).apply(
        lambda g: day.loc[g.index].min()
    )
    day_is_week_start = day.map(
        lambda d: None
    )  # placeholder, overwritten below
    week_start_map = first_day_of_week.to_dict()
    day_is_week_start = pd.Series(
        [
            1.0 if day.loc[t] == week_start_map[week_id.loc[t]] else 0.0
            for t in idx
        ],
        index=idx,
    )

    sma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=idx)
    out["session_open"] = session_open
    out["session_return"] = session_return
    out["is_last_bar_of_day"] = is_last_bar_of_day
    out["is_first_day_of_week"] = day_is_week_start
    out["sma_tendencia"] = sma_tendencia

    return out


def generate_signals(df, umbral_caida, n_tendencia, hold_bars):
    ind = indicators(df, umbral_caida, n_tendencia, hold_bars)

    session_return = ind["session_return"]
    is_last_bar_of_day = ind["is_last_bar_of_day"] > 0.5
    is_first_day_of_week = ind["is_first_day_of_week"] > 0.5
    sma_tendencia = ind["sma_tendencia"]

    caida_real = session_return < -umbral_caida
    filtro_tendencia = df["close"] > sma_tendencia

    entries = (
        is_last_bar_of_day
        & is_first_day_of_week
        & caida_real
        & filtro_tendencia
    ).fillna(False)

    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits