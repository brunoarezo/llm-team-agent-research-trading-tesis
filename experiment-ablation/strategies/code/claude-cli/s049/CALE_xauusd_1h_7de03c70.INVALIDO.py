import pandas as pd
import numpy as np

# --- Constantes estructurales del calendario (no son parámetros libres:
# están fijadas por la estructura horaria de las sesiones, no se optimizan) ---
US_CLOSE_HOUR = 21       # hora (UTC) que marca el cierre de referencia de la sesión americana
LONDON_OPEN_HOUR = 8     # hora (UTC) de apertura de la sesión de Londres
US_CASH_OPEN_HOUR = 13   # barra 1h que cubre la apertura de efectivo de EE. UU. (~13:30 UTC)

PARAM_SPACE = {
    "a": (1.0, 3.0, "float"),          # múltiplo de la desviación típica del retorno nocturno
    "n": (10, 60, "int"),              # días usados para estimar la desviación típica nocturna
    "b": (1.0, 4.0, "float"),          # múltiplo del ATR diario para excluir dislocaciones
    "atr_period": (5, 30, "int"),      # periodo (en días) del ATR diario
}


def _session_building_blocks(df):
    """Construye las series auxiliares (hora, día calendario, día de sesión de
    Londres) y los agregados diarios necesarios, todos alineados sin usar
    información futura."""
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    date_norm = pd.Series(idx.normalize(), index=idx)

    # Las barras nocturnas (hour >= US_CLOSE_HOUR o hour < LONDON_OPEN_HOUR)
    # pertenecen al "día de sesión" en el que se abre Londres a continuación.
    offset_days = pd.Series(
        np.where(hour.values >= LONDON_OPEN_HOUR, 1, 0), index=idx
    )
    session_date = date_norm + pd.to_timedelta(offset_days, unit="D")

    overnight_mask = (hour >= US_CLOSE_HOUR) | (hour < LONDON_OPEN_HOUR)

    close_us = df["close"].where(hour == US_CLOSE_HOUR)
    close_pre_london = df["close"].where(hour == (LONDON_OPEN_HOUR - 1))
    high_night = df["high"].where(overnight_mask)
    low_night = df["low"].where(overnight_mask)

    daily_us_close = close_us.groupby(session_date).max()
    daily_pre_london_close = close_pre_london.groupby(session_date).max()
    daily_high = high_night.groupby(session_date).max()
    daily_low = low_night.groupby(session_date).min()

    daily_overnight_return = daily_pre_london_close / daily_us_close - 1.0
    daily_overnight_range = daily_high - daily_low

    return hour, date_norm, session_date, overnight_mask, \
        daily_us_close, daily_pre_london_close, daily_low, \
        daily_overnight_return, daily_overnight_range


def _daily_atr(df, atr_period):
    """ATR diario calculado sobre velas diarias (resample calendario), sin
    usar el día en curso: se desplaza un día para que el filtro esté
    disponible antes de que abra Londres."""
    daily_ohlc = df[["high", "low", "close"]].resample("1D").agg(
        {"high": "max", "low": "min", "close": "last"}
    )
    prev_close = daily_ohlc["close"].shift(1)
    tr = pd.concat(
        [
            daily_ohlc["high"] - daily_ohlc["low"],
            (daily_ohlc["high"] - prev_close).abs(),
            (daily_ohlc["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    min_p = max(3, atr_period // 2)
    atr = tr.rolling(atr_period, min_periods=min_p).mean()
    # se desplaza un día: el ATR usado para filtrar la noche de hoy solo
    # incorpora información hasta el cierre de ayer.
    return atr.shift(1)


def indicators(df, a, n, b, atr_period):
    hour, date_norm, session_date, overnight_mask, \
        daily_us_close, daily_pre_london_close, daily_low, \
        daily_overnight_return, daily_overnight_range = _session_building_blocks(df)

    min_p_std = max(3, n // 3)
    daily_overnight_std = daily_overnight_return.shift(1).rolling(
        n, min_periods=min_p_std
    ).std()

    daily_atr = _daily_atr(df, atr_period)

    overnight_return = session_date.map(daily_overnight_return)
    overnight_std = session_date.map(daily_overnight_std)
    overnight_range = session_date.map(daily_overnight_range)
    atr_ref = session_date.map(daily_atr)
    us_close_ref = session_date.map(daily_us_close)
    overnight_low_ref = session_date.map(daily_low)

    threshold = -a * overnight_std
    range_limit = b * atr_ref

    out = pd.DataFrame(index=df.index)
    out["overnight_return"] = overnight_return
    out["overnight_std"] = overnight_std
    out["threshold"] = threshold
    out["overnight_range"] = overnight_range
    out["range_limit"] = range_limit
    out["us_close_ref"] = us_close_ref
    out["overnight_low_ref"] = overnight_low_ref
    out["hour"] = hour.astype(float)
    return out


def generate_signals(df, a, n, b, atr_period):
    ind = indicators(df, a, n, b, atr_period)

    is_london_open = ind["hour"] == float(LONDON_OPEN_HOUR)
    entry_raw = (
        is_london_open
        & ind["overnight_return"].notna()
        & ind["overnight_std"].notna()
        & ind["overnight_range"].notna()
        & ind["range_limit"].notna()
        & (ind["overnight_return"] < ind["threshold"])
        & (ind["overnight_range"] <= ind["range_limit"])
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hours = ind["hour"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    entry_flags = entry_raw.to_numpy()
    stop_ref = ind["overnight_low_ref"].to_numpy()
    target_ref = ind["us_close_ref"].to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    position_open = False
    stop_level = np.nan
    target_level = np.nan

    for i in range(len(df)):
        if position_open:
            if lows[i] < stop_level:
                exits_arr[i] = True
                position_open = False
                continue
            if closes[i] >= target_level:
                exits_arr[i] = True
                position_open = False
                continue
            if hours[i] == float(US_CASH_OPEN_HOUR):
                exits_arr[i] = True
                position_open = False
                continue
        else:
            if entry_flags[i]:
                entries_arr[i] = True
                position_open = True
                stop_level = stop_ref[i]
                target_level = target_ref[i]

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits