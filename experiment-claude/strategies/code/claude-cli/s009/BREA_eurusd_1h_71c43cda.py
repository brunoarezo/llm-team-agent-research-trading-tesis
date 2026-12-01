import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.3, 1.5, "float"),
    "atr_periodo": (5, 30, "int"),
    "asian_end_hour": (5, 9, "int"),
    "session_close_hour": (14, 18, "int"),
}


def _asian_range(df, asian_end_hour):
    """Rango asiático (max/min) formado por las barras con hour < asian_end_hour,
    acumulado y luego mantenido fijo (ffill) durante el resto de cada día.
    Solo usa información pasada o presente dentro del propio día: nunca mira
    barras futuras."""
    idx = df.index
    hour = idx.hour
    day = idx.normalize()

    is_asian = pd.Series(hour < asian_end_hour, index=idx)

    high_masked = df["high"].where(is_asian)
    low_masked = df["low"].where(is_asian)

    asian_high = high_masked.groupby(day).cummax()
    asian_high = asian_high.groupby(day).ffill()

    asian_low = low_masked.groupby(day).cummin()
    asian_low = asian_low.groupby(day).ffill()

    return asian_high, asian_low


def _atr_daily_equivalent(df, atr_periodo):
    """ATR(atr_periodo) calculado sobre barras diarias (resample del 1h),
    desplazado un día completo: el valor asignado al día D usa solo
    información hasta el cierre del día D-1, por lo que es seguro usarlo
    como filtro desde la primera barra del día D (p.ej. a las 07:00 UTC)."""
    daily = df[["high", "low", "close"]].resample("1D").agg(
        {"high": "max", "low": "min", "close": "last"}
    ).dropna(how="all")

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()
    atr_causal = atr.shift(1)

    day = df.index.normalize()
    atr_hourly = atr_causal.reindex(day).to_numpy()
    return pd.Series(atr_hourly, index=df.index)


def indicators(df, k, atr_periodo, asian_end_hour, session_close_hour):
    asian_high, asian_low = _asian_range(df, asian_end_hour)
    asian_range = asian_high - asian_low
    atr_daily = _atr_daily_equivalent(df, atr_periodo)

    out = pd.DataFrame(
        {
            "asian_high": asian_high,
            "asian_low": asian_low,
            "asian_range": asian_range,
            "atr_daily_equiv": atr_daily,
            "compression_threshold": k * atr_daily,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, atr_periodo, asian_end_hour, session_close_hour):
    ind = indicators(df, k, atr_periodo, asian_end_hour, session_close_hour)

    hour = df.index.hour
    day = df.index.normalize()

    asian_high = ind["asian_high"]
    asian_low = ind["asian_low"]
    asian_range = ind["asian_range"]
    atr_daily = ind["atr_daily_equiv"]

    # Ventana de entrada: desde el fin de la sesión asiática hasta antes del
    # cierre europeo (que se reserva como barra de salida forzada).
    in_entry_window = (hour >= asian_end_hour) & (hour < session_close_hour)

    # Rango asiático comprimido respecto al ATR diario equivalente (causal).
    compressed = asian_range < (k * atr_daily)

    # Ruptura: cierre por encima del máximo del rango asiático (rango que
    # excluye por construcción la propia barra de entrada).
    breakout = df["close"] > asian_high

    candidate = in_entry_window & compressed & breakout

    # Una sola operación por día: nos quedamos solo con la primera barra
    # candidata de cada día.
    day_series = pd.Series(day, index=df.index)
    cum_candidates = candidate.groupby(day_series).cumsum()
    entries = candidate & (cum_candidates == 1)

    # Salida por stop: cierre por debajo del mínimo del rango asiático,
    # dentro de la ventana de sesión (evita comparar con el rango del día
    # anterior en las primeras horas del día siguiente).
    stop_out = (hour >= asian_end_hour) & (hour <= session_close_hour) & (
        df["close"] < asian_low
    )

    # Salida por tiempo: barra de cierre de la sesión europea.
    time_out = hour == session_close_hour

    exits = stop_out | time_out

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits