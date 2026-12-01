import pandas as pd

PARAM_SPACE = {
    "compression_pct": (20.0, 60.0, "float"),
    "lookback_days": (10, 50, "int"),
    "entry_window_hours": (1, 8, "int"),
    "exit_hour": (9, 17, "int"),
    "exit_level_frac": (0.2, 0.8, "float"),
}


def indicators(df, compression_pct, lookback_days, entry_window_hours, exit_hour, exit_level_frac):
    # Hora del día en fracción decimal (00:00 -> 0.0, 06:15 -> 6.25, ...)
    hour_frac = pd.Series(df.index.hour + df.index.minute / 60.0, index=df.index)

    # Clave de sesión (día calendario, hora servidor)
    day = pd.Series(df.index.normalize(), index=df.index)

    # Rango asiático: solo velas entre 00:00 (incluida) y 06:00 (excluida)
    asian_mask = hour_frac < 6.0
    asian_high_raw = df["high"].where(asian_mask)
    asian_low_raw = df["low"].where(asian_mask)

    daily_high = asian_high_raw.groupby(day).max()
    daily_low = asian_low_raw.groupby(day).min()
    daily_range = daily_high - daily_low

    # Umbral de compresión: percentil `compression_pct` de las amplitudes de los
    # `lookback_days` días PREVIOS (shift(1) excluye el día actual -> nada de fuga).
    min_p = max(5, lookback_days // 2)
    daily_threshold = (
        daily_range.shift(1)
        .rolling(lookback_days, min_periods=min_p)
        .quantile(compression_pct / 100.0)
    )

    asian_high = day.map(daily_high)
    asian_low = day.map(daily_low)
    asian_range = day.map(daily_range)
    range_threshold = day.map(daily_threshold)

    # Nivel de salida anticipada: punto entre el mínimo y el máximo asiático,
    # controlado por exit_level_frac (0.5 = punto medio).
    exit_level = asian_low + exit_level_frac * (asian_high - asian_low)

    out = pd.DataFrame(
        {
            "hour_frac": hour_frac,
            "asian_high": asian_high,
            "asian_low": asian_low,
            "asian_range": asian_range,
            "range_threshold": range_threshold,
            "exit_level": exit_level,
        },
        index=df.index,
    )
    # exit_hour solo se usa en generate_signals para la ventana temporal de salida,
    # pero lo dejamos también como referencia continua en el índice de horas.
    out["exit_hour_ref"] = float(exit_hour)
    return out


def generate_signals(df, compression_pct, lookback_days, entry_window_hours, exit_hour, exit_level_frac):
    ind = indicators(
        df,
        compression_pct,
        lookback_days,
        entry_window_hours,
        exit_hour,
        exit_level_frac,
    )

    hour_frac = ind["hour_frac"]
    asian_high = ind["asian_high"]
    asian_range = ind["asian_range"]
    range_threshold = ind["range_threshold"]
    exit_level = ind["exit_level"]

    day = pd.Series(df.index.normalize(), index=df.index)

    # Ventana de entrada: de 06:00 a 06:00 + entry_window_hours
    in_entry_window = (hour_frac >= 6.0) & (hour_frac < 6.0 + entry_window_hours)

    # Rango asiático anormalmente comprimido frente a su propia historia reciente
    compressed = asian_range.notna() & range_threshold.notna() & (asian_range < range_threshold)

    # Ruptura al alza del máximo asiático
    breakout = df["close"] > asian_high

    raw_entry = in_entry_window & compressed & breakout

    # Solo la PRIMERA barra de ruptura de cada día (evita reentradas el mismo día)
    entry_rank = raw_entry.groupby(day).cumsum()
    entries = raw_entry & (entry_rank == 1)

    # Salida forzada: cierre de la barra que empieza en `exit_hour`:00
    forced_exit = (hour_frac >= float(exit_hour)) & (hour_frac < float(exit_hour) + 0.25)

    # Salida anticipada: el precio retrocede por debajo del nivel de referencia
    # dentro del franco de tiempo entre el fin de la sesión asiática y la salida forzada
    retrace_exit = (
        exit_level.notna()
        & (df["close"] < exit_level)
        & (hour_frac >= 6.0)
        & (hour_frac < float(exit_hour))
    )

    exits = forced_exit | retrace_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits