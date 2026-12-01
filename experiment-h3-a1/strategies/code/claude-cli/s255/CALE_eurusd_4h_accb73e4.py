import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Patrón de día de la semana en EURUSD 4h: acumulación del tramo medio de
# semana.
#
# Tesis: el flujo corporativo / de rebalanceo con liquidación T+2 se
# concentra a mitad de semana para valer viernes; el lunes carga el hueco de
# fin de semana. Se compra en el día objetivo (dia_entrada) cuando la sesión
# previa (ya cerrada) mostró debilidad frente a su media de filtro_n días, y
# se cierra transcurridas hold_bars barras de 4h o al empezar el día
# siguiente a dia_salida (lo que ocurra antes).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),        # 0=lunes ... 4=viernes
    "dia_salida": (0, 4, "int"),         # 0=lunes ... 4=viernes
    "filtro_n": (5, 30, "int"),          # ventana (en días) de la media de referencia
    "umbral_debilidad": (-0.05, 0.05, "float"),  # desviación exigida vs. la media
    "hold_bars": (2, 30, "int"),         # barras de 4h máximas en posición
}


def _compute_core(df, dia_entrada, dia_salida, filtro_n, umbral_debilidad, hold_bars):
    """Calcula todas las series intermedias (sin usar información futura)."""
    close = df["close"]

    # Clave de día calendario por barra (normaliza a medianoche, agrupa las
    # ~6 barras de 4h de cada sesión diaria).
    day_key = df.index.normalize()
    day_key_series = pd.Series(day_key, index=df.index)

    # Día de la semana de cada barra (0=lunes ... 6=domingo).
    weekday_series = pd.Series(df.index.dayofweek.astype(float), index=df.index)

    # Primera barra de cada día: solo usa la barra actual y la anterior
    # (shift hacia atrás, nunca hacia adelante).
    is_first_bar_of_day = day_key_series != day_key_series.shift(1)

    # Día de la semana de la sesión previa (conocido en la primera barra del
    # día actual, porque la sesión anterior ya cerró por completo).
    prev_weekday = weekday_series.shift(1)

    # Último cierre de cada día calendario (serie diaria, una observación
    # por día) y su media móvil de filtro_n días.
    daily_close = close.groupby(day_key).last()
    daily_mean = daily_close.rolling(filtro_n, min_periods=filtro_n).mean()

    # Desplazadas un día: el valor asignado al día D es el de la sesión
    # D-1, la única información disponible al abrir la barra de hoy.
    prev_daily_close = daily_close.shift(1)
    prev_daily_mean = daily_mean.shift(1)

    prev_close_per_bar = pd.Series(
        prev_daily_close.reindex(day_key).to_numpy(), index=df.index
    )
    prev_mean_per_bar = pd.Series(
        prev_daily_mean.reindex(day_key).to_numpy(), index=df.index
    )

    # Desviación continua del cierre previo frente a su media de referencia.
    deviation = prev_close_per_bar / prev_mean_per_bar - 1.0

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday_series
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["prev_close"] = prev_close_per_bar
    out["prev_mean"] = prev_mean_per_bar
    out["deviation"] = deviation

    # Condición de entrada: primera barra del día objetivo, con la sesión
    # previa ya cerrada y suficientemente débil frente a su media.
    entry_condition = (
        is_first_bar_of_day
        & (weekday_series == float(dia_entrada))
        & prev_close_per_bar.notna()
        & prev_mean_per_bar.notna()
        & (deviation < umbral_debilidad)
    ).fillna(False)

    # Disparador de calendario para la salida: primera barra del día que
    # sigue a dia_salida (la sesión de dia_salida ya cerró por completo).
    exit_calendar = (
        is_first_bar_of_day & (prev_weekday == float(dia_salida))
    ).fillna(False)

    out["entry_condition"] = entry_condition.astype(float)
    out["exit_calendar"] = exit_calendar.astype(float)

    # Salida por tiempo: hold_bars barras de 4h después de cada entrada.
    entries_arr = entry_condition.to_numpy()
    n = len(df)
    exit_hold_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries_arr)
    if entry_positions.size > 0:
        target_positions = entry_positions + int(hold_bars)
        valid = target_positions < n
        exit_hold_arr[target_positions[valid]] = True

    out["exit_hold"] = exit_hold_arr.astype(float)

    exits_arr = exit_hold_arr | exit_calendar.to_numpy()

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return out, entries, exits


def indicators(df, dia_entrada, dia_salida, filtro_n, umbral_debilidad, hold_bars):
    out, _, _ = _compute_core(
        df, dia_entrada, dia_salida, filtro_n, umbral_debilidad, hold_bars
    )
    return out


def generate_signals(df, dia_entrada, dia_salida, filtro_n, umbral_debilidad, hold_bars):
    _, entries, exits = _compute_core(
        df, dia_entrada, dia_salida, filtro_n, umbral_debilidad, hold_bars
    )
    return entries, exits