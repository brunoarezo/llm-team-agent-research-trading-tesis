import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buf": (0.1, 1.2, "float"),
    "na": (10, 60, "int"),
    "hold": (6, 36, "int"),
}

BROKER_HOURS_ILLIQUID = (0, 4, 8)
BROKER_HOURS_CANDIDATE = (12, 16)
BARS_PER_DAY = 6


def _broker_day(index):
    # El dia de broker arranca en la barra 00:00 y agrupa hasta la de 20:00.
    hour = index.hour
    day_start = index.normalize()
    # Las barras de 00:00..20:00 del mismo dia natural pertenecen al mismo dia de broker.
    return day_start + pd.to_timedelta((hour // 24), unit="h")


def indicators(df, buf, na, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = df.index.hour
    broker_day = df.index.normalize()

    # ATR sobre na barras de 4h anteriores, dato cerrado (sin la barra actual).
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=na, min_periods=na).mean().shift(1)

    is_illiquid = pd.Series(np.isin(hour, BROKER_HOURS_ILLIQUID), index=df.index)
    high_illiquid = high.where(is_illiquid)

    # Nivel(d): maximo de los high de las barras iliquidas (00:00,04:00,08:00) del dia d.
    nivel_por_dia = high_illiquid.groupby(broker_day).transform(
        lambda s: s.ffill()
    )
    # Aseguramos que el nivel solo se conoce una vez cerradas las tres barras iliquidas
    # (08:00 ya cerrada) -> usamos el ultimo valor acumulado dentro del dia, disponible
    # desde la barra siguiente a 08:00 en adelante.
    nivel_acumulado = high_illiquid.groupby(broker_day).cummax()
    # Nivel del dia completo (una vez que 00,04,08 ya cerraron) se propaga hacia adelante
    # dentro del mismo dia de broker, de modo que en 12:00 y 16:00 ya esta disponible.
    nivel_dia = nivel_acumulado.groupby(broker_day).ffill()

    threshold = nivel_dia + buf * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["nivel_dia"] = nivel_dia
    out["threshold"] = threshold
    out["hour"] = hour
    return out


def generate_signals(df, buf, na, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    hour = df.index.hour

    ind = indicators(df, buf, na, hold)
    nivel_dia = ind["nivel_dia"]
    threshold = ind["threshold"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_candidate = np.isin(hour, BROKER_HOURS_CANDIDATE)
    is_midnight = (hour == 0)

    broker_day_arr = df.index.normalize().values

    in_position = False
    entry_idx = -1
    entry_nivel = np.nan

    valid = (~threshold.isna()) & (~nivel_dia.isna()) & (~atr.isna())

    close_vals = close.values
    threshold_vals = threshold.values
    nivel_vals = nivel_dia.values
    valid_vals = valid.values
    day_of_entry = None

    last_day_entered = None

    for i in range(n):
        if not in_position:
            if is_candidate[i] and valid_vals[i]:
                if close_vals[i] > threshold_vals[i]:
                    current_day = broker_day_arr[i]
                    if last_day_entered is None or current_day != last_day_entered:
                        entries.iloc[i] = True
                        in_position = True
                        entry_idx = i
                        entry_nivel = nivel_vals[i]
                        last_day_entered = current_day
        else:
            # No evaluar salidas en la barra de medianoche (00:00): se posterga.
            if is_midnight[i]:
                continue

            bars_held = i - entry_idx
            clock_exit = bars_held >= hold

            invalidation_exit = False
            if not np.isnan(entry_nivel) and not np.isnan(close_vals[i]):
                if close_vals[i] < entry_nivel:
                    invalidation_exit = True

            if clock_exit or invalidation_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_nivel = np.nan

    return entries, exits