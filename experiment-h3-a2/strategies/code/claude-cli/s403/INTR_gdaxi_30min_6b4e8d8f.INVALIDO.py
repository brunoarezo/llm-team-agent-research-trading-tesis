import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras_apertura": (2, 6, "int"),
    "umbral_rango": (0.05, 0.6, "float"),
    "hold_bars": (2, 10, "int"),
}


def _session_day(df):
    # Día de sesión: se asume que el índice ya corresponde a una única sesión
    # europea por día de calendario (gdaxi, 30min).
    return pd.Series(df.index.date, index=df.index)


def indicators(df, n_barras_apertura, umbral_rango, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    day = _session_day(df)

    grouped = df.groupby(day)

    # Posición de la barra dentro de la sesión (0 = primera barra cotizada).
    bar_number = grouped.cumcount()

    # Open de la primera barra cotizada de la sesión en curso (valor causal:
    # la primera barra ya ocurrió en o antes de la barra actual).
    open_primera_sesion = grouped["open"].transform("first")

    # Rango de la sesión anterior COMPLETA y cerrada (high-low agregados de
    # todo el día anterior, nunca del día en curso).
    daily_high = grouped["high"].max()
    daily_low = grouped["low"].min()
    daily_range = (daily_high - daily_low).sort_index()
    rango_prev_por_dia = daily_range.shift(1)
    rango_prev = day.map(rango_prev_por_dia)

    # Desplazamiento del tramo de apertura: close actual vs open de la
    # primera barra de la sesión en curso. Solo usa datos ya cerrados.
    desplazamiento = close - open_primera_sesion

    # Fracción del desplazamiento respecto al rango de la sesión anterior.
    with np.errstate(divide="ignore", invalid="ignore"):
        desplazamiento_ratio = np.where(
            rango_prev > 0, desplazamiento / rango_prev, np.nan
        )
    desplazamiento_ratio = pd.Series(desplazamiento_ratio, index=df.index)

    # Posición del cierre dentro del rango (high-low) de la propia barra:
    # 0 = en el low, 1 = en el high.
    bar_range = high - low
    with np.errstate(divide="ignore", invalid="ignore"):
        close_pos = np.where(bar_range > 0, (close - low) / bar_range, np.nan)
    close_pos = pd.Series(close_pos, index=df.index)

    out = pd.DataFrame(
        {
            "bar_number": bar_number,
            "open_primera_sesion": open_primera_sesion,
            "rango_prev": rango_prev,
            "desplazamiento": desplazamiento,
            "desplazamiento_ratio": desplazamiento_ratio,
            "close_pos": close_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_barras_apertura, umbral_rango, hold_bars):
    close = df["close"]
    ind = indicators(df, n_barras_apertura, umbral_rango, hold_bars)

    day = _session_day(df)
    grouped_day = day

    # Barra objetivo: la n-ésima barra cotizada de la sesión (0-indexada).
    barra_objetivo = (ind["bar_number"] == (n_barras_apertura - 1))

    rango_prev_valido = ind["rango_prev"] > 0

    desplazamiento_fuerte = ind["desplazamiento"] <= (
        -umbral_rango * ind["rango_prev"]
    )

    cierre_tercio_superior = ind["close_pos"] >= (2.0 / 3.0)

    condicion_entrada = (
        barra_objetivo
        & rango_prev_valido
        & desplazamiento_fuerte
        & cierre_tercio_superior
    ).fillna(False)

    # Última barra cotizada de cada sesión (estructura de calendario, no
    # precio futuro): se usa para forzar el cierre al final de la sesión.
    last_bar_of_day = pd.Series(False, index=df.index)
    last_idx_per_day = df.groupby(grouped_day).apply(lambda g: g.index[-1])
    last_bar_of_day.loc[last_idx_per_day.values] = True

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_primera_sesion = ind["open_primera_sesion"]

    in_position = False
    bars_held = 0
    entry_open_ref = None

    idx = df.index
    n = len(df)
    for i in range(n):
        if in_position:
            bars_held += 1
            precio_actual = close.iloc[i]
            recupera_open = (
                entry_open_ref is not None and precio_actual >= entry_open_ref
            )
            cumple_hold = bars_held >= hold_bars
            fin_sesion = bool(last_bar_of_day.iloc[i])

            if recupera_open or cumple_hold or fin_sesion:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_open_ref = None

        if (not in_position) and bool(condicion_entrada.iloc[i]):
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_open_ref = open_primera_sesion.iloc[i]

    return entries, exits