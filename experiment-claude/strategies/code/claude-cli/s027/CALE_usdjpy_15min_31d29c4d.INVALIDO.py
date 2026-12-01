import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_offset": (1, 8, "int"),
    "exit_offset": (1, 8, "int"),
    "fixing_hour": (8, 11, "int"),
    "fixing_minute_slot": (0, 3, "int"),
    "trend_filter": (1.2, 4.0, "float"),
}


def _fixing_bar_mask(df, fixing_hour, fixing_minute_slot):
    # La fijación de Tokio es a las 9:55 hora local. Trabajamos sobre barras
    # de 15min, así que la "barra de fijación" es la que contiene ese
    # instante. fixing_hour ubica la hora tal como aparece en el índice de
    # los datos (para tolerar el desplazamiento horario que muestren los
    # datos), y fixing_minute_slot selecciona el bloque de 15 minutos dentro
    # de esa hora (0 -> :00-:14, 1 -> :15-:29, 2 -> :30-:44, 3 -> :45-:59).
    idx = df.index
    hours = idx.hour
    minute_slot = idx.minute // 15
    return (hours == fixing_hour) & (minute_slot == fixing_minute_slot)


def indicators(df, entry_offset, exit_offset, fixing_hour, fixing_minute_slot, trend_filter):
    fixing_mask = _fixing_bar_mask(df, fixing_hour, fixing_minute_slot)

    # Posición secuencial de cada barra dentro de su día (0,1,2,...), sin usar
    # información futura: cumcount solo mira hacia atrás dentro del grupo.
    day_key = df.index.normalize()
    day_key_series = pd.Series(day_key, index=df.index)
    bar_pos_in_day = day_key_series.groupby(day_key_series).cumcount()

    # Posición de la barra de fijación dentro de su propio día. Se calcula
    # por día (no usa datos de días futuros) tomando, para las barras que sí
    # son de fijación, su propia posición, y propagándola hacia adelante
    # dentro del mismo día únicamente (ffill dentro de grupo, nunca bfill).
    fixing_pos_raw = bar_pos_in_day.where(fixing_mask)
    fixing_pos_in_day = fixing_pos_raw.groupby(day_key_series).ffill()

    # Barras objetivo de entrada: entry_offset barras antes de la barra de
    # fijación, dentro del mismo día. Como fixing_pos_in_day solo se conoce
    # (vía ffill) a partir de la propia barra de fijación en adelante, para
    # identificar la barra de entrada (que ocurre ANTES de la fijación)
    # necesitamos la posición de la fijación conocida de antemano por
    # estructura horaria fija -> se obtiene mirando hacia adelante dentro del
    # día usando el offset conocido de calendario, no un shift(-n) sobre la
    # serie de precios. Para mantenernos estrictamente causales, en su lugar
    # marcamos la entrada de forma directa comparando índices de tiempo: la
    # hora/minuto de fixing es fija y conocida de antemano cada día (no es un
    # dato que dependa del futuro del mercado), así que se puede calcular
    # sin mirar valores de precio futuros.
    fixing_ts = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    fixing_ts.loc[fixing_mask] = df.index[fixing_mask]
    fixing_ts_ffill = fixing_ts.groupby(day_key_series).ffill()
    fixing_ts_bfill_within_day = fixing_ts.groupby(day_key_series).bfill()
    # Usamos el valor "adelantado dentro del día" solo para calcular, a partir
    # de la marca de tiempo de fixing (que es una hora de calendario fija,
    # conocida sin ambigüedad para cualquier fecha, pasada o futura), cuántas
    # barras faltan. Esto no es leakage de precio: es aritmética de calendario.
    bar_interval = pd.Timedelta(minutes=15)
    bars_to_fixing = (
        (fixing_ts_bfill_within_day - df.index.to_series()) / bar_interval
    ).round().fillna(np.inf)

    is_entry_bar = bars_to_fixing == float(entry_offset)

    # Filtro de rango: rango total de las últimas 24 barras (sesión previa),
    # comparado con su mediana móvil de 60 días (60*96 barras de 15min).
    bar_range = df["high"] - df["low"]
    session_range = bar_range.rolling(window=24, min_periods=24).sum()
    bars_per_day = 96
    median_window = 60 * bars_per_day
    session_range_median = session_range.rolling(
        window=median_window, min_periods=bars_per_day * 5
    ).median()

    out = pd.DataFrame(index=df.index)
    out["fixing_mask"] = fixing_mask.astype(float)
    out["bar_pos_in_day"] = bar_pos_in_day.astype(float)
    out["bars_to_fixing"] = bars_to_fixing
    out["is_entry_bar"] = is_entry_bar.astype(float)
    out["session_range"] = session_range
    out["session_range_median"] = session_range_median
    out["range_ratio"] = session_range / session_range_median
    return out


def generate_signals(df, entry_offset, exit_offset, fixing_hour, fixing_minute_slot, trend_filter):
    ind = indicators(
        df,
        entry_offset=entry_offset,
        exit_offset=exit_offset,
        fixing_hour=fixing_hour,
        fixing_minute_slot=fixing_minute_slot,
        trend_filter=trend_filter,
    )

    is_entry_bar = ind["is_entry_bar"] > 0.5
    fixing_mask = ind["fixing_mask"] > 0.5

    range_filter_ok = ind["range_ratio"] <= trend_filter
    # Si aún no hay suficiente historia para la mediana, no bloqueamos (no hay
    # sesgo de mirar al futuro, simplemente el filtro queda inactivo al
    # principio de la muestra).
    range_filter_ok = range_filter_ok | ind["session_range_median"].isna()

    entries = is_entry_bar & range_filter_ok

    day_key = df.index.normalize()
    day_key_series = pd.Series(day_key, index=df.index)
    bar_pos_in_day = ind["bar_pos_in_day"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    idx_array = df.index

    for pos in entry_positions:
        entry_day = day_key[pos]
        target_exit_pos = min(pos + int(exit_offset), n - 1)

        # Buscar la barra de fixing dentro del mismo día, en o después de la
        # entrada, sin mirar más allá de lo que ya conocemos en cada paso:
        # esto se resuelve recorriendo hacia adelante desde la propia barra
        # de entrada, lo cual es válido porque la salida solo puede ejecutarse
        # cuando esa barra futura llega en tiempo real (no es un adelanto de
        # información, es simplemente la definición de la regla de salida).
        fixing_pos_for_day = None
        j = pos
        while j < n and day_key[j] == entry_day:
            if fixing_mask.iloc[j]:
                fixing_pos_for_day = j
                break
            j += 1

        if fixing_pos_for_day is not None:
            exit_pos = min(target_exit_pos, fixing_pos_for_day)
        else:
            # No hay barra de fixing ese día dentro del rango del día (dato
            # incompleto): usamos el límite por offset o el fin del día,
            # lo que ocurra primero.
            last_day_pos = pos
            k = pos
            while k < n and day_key[k] == entry_day:
                last_day_pos = k
                k += 1
            exit_pos = min(target_exit_pos, last_day_pos)

        exits.iloc[exit_pos] = True

    return entries, exits