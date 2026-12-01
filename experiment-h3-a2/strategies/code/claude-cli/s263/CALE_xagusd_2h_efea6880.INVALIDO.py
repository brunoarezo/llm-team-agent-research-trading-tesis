import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: Prima de calendario por día de la semana en XAGUSD
# Sesgo del arranque de semana metalero (calendar_pattern, timeframe 2h)
#
# Tesis: el ajuste de posiciones de margen de fin de semana obliga a
# reconstruir exposición larga al arranque de un día concreto de la semana
# (dia_entrada). Se exige que la semana previa haya cerrado con retorno
# negativo (sugiriendo posiciones previamente liquidadas / desapalancadas) y
# que el volumen de tics de la barra previa esté por encima de su propia
# media móvil (confirmación de flujo forzado, no expectativa direccional).
# Se sale por tiempo (hold_bars) o al cierre del mismo día, lo que ocurra
# primero.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),   # 0=lunes ... 4=viernes
    "ultimas_n": (5, 60, "int"),    # barras cerradas usadas para el retorno de "semana previa"
    "vol_n": (5, 50, "int"),        # ventana de la media de volumen de tics
    "hold_bars": (1, 12, "int"),    # barras máximas en posición tras la entrada
}


def indicators(df, dia_entrada, ultimas_n, vol_n, hold_bars):
    """Valores continuos/intermedios usados para construir las señales."""
    close = df["close"]
    volume = df["volume"]

    # Día de la semana de cada barra (0=lunes ... 6=domingo)
    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    # Primera barra de cada sesión diaria: la fecha (sin hora) cambia respecto
    # a la barra anterior. Solo usa el índice (conocido de antemano), no
    # precios ni volumen futuros.
    date_part = pd.Series(df.index.normalize(), index=df.index)
    first_bar_of_day = (date_part != date_part.shift(1)).astype(float)
    if len(first_bar_of_day) > 0:
        first_bar_of_day.iloc[0] = 1.0

    # Retorno de las últimas "ultimas_n" barras CERRADAS antes de la barra
    # actual (estrictamente pasado: usa shift(1) y shift(1+ultimas_n)).
    n_bar_return = close.shift(1) / close.shift(1 + ultimas_n) - 1.0

    # Media móvil de volumen de tics calculada con barras pasadas (incluye
    # hasta la barra previa, nunca la actual) y volumen de la barra previa.
    vol_avg = volume.rolling(vol_n).mean().shift(1)
    prev_volume = volume.shift(1)
    vol_ratio = prev_volume / vol_avg

    out = pd.DataFrame(
        {
            "dow": dow,
            "first_bar_of_day": first_bar_of_day,
            "n_bar_return": n_bar_return,
            "vol_avg": vol_avg,
            "prev_volume": prev_volume,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, ultimas_n, vol_n, hold_bars):
    ind = indicators(df, dia_entrada, ultimas_n, vol_n, hold_bars)
    n = len(df)

    is_target_day = ind["dow"] == float(dia_entrada)
    is_first_bar = ind["first_bar_of_day"] == 1.0
    week_return_negative = ind["n_bar_return"] < 0.0
    volume_above_avg = ind["prev_volume"] > ind["vol_avg"]

    entries = (
        is_target_day
        & is_first_bar
        & week_return_negative
        & volume_above_avg
    ).fillna(False)

    exits = pd.Series(False, index=df.index)

    if entries.any() and n > 0:
        # Posición (entera) del último bar de cada día calendario, alineada
        # con el índice: usa solo la estructura temporal del propio df
        # (conocida de antemano), no precios ni volúmenes futuros.
        positions = pd.Series(np.arange(n), index=df.index)
        date_part = pd.Series(df.index.normalize(), index=df.index)
        last_pos_of_day = positions.groupby(date_part).transform("max")

        entry_positions = np.flatnonzero(entries.to_numpy())
        target_exit = np.minimum(
            entry_positions + hold_bars,
            last_pos_of_day.to_numpy()[entry_positions],
        )
        target_exit = np.clip(target_exit, 0, n - 1)

        exits_arr = exits.to_numpy()
        exits_arr[target_exit] = True
        exits = pd.Series(exits_arr, index=df.index)

    return entries, exits