import pandas as pd

PARAM_SPACE = {
    "asia_n": (4, 16, "int"),
    "trend_n": (20, 100, "int"),
    "range_mult": (0.3, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "stop_n": (2, 10, "int"),
}

# Horas fijas en UTC: ventana europea (apertura de Londres + primeras horas de NY)
# y hora de cierre forzado dentro de la ventana americana. No son parámetros
# libres: son el "reloj" del patrón intradía, fijado por el diseño de la idea.
BREAK_START = 8    # apertura de Londres
BREAK_END = 15      # primeras horas de Nueva York
EXIT_HOUR = 20      # cierre forzado, tarde de Nueva York


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, asia_n, trend_n, range_mult, atr_n, stop_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hours = pd.Series(df.index.hour, index=df.index)
    dates = pd.Series(df.index.date, index=df.index)

    # Sesión asiática = las asia_n barras que preceden al arranque europeo,
    # dentro del mismo día. Solo usa horas < BREAK_START.
    asia_start_hour = max(0, BREAK_START - int(asia_n))
    asian_mask = (hours >= asia_start_hour) & (hours < BREAK_START)

    # Máximo/mínimo del día limitado a las barras asiáticas (groupby por
    # fecha). El valor se revela SOLO a partir de BREAK_START: en ese
    # instante todas las barras asiáticas del día ya cerraron, así que no hay
    # fuga de información futura (antes de BREAK_START se deja en NaN).
    asian_high_masked = high.where(asian_mask)
    asian_low_masked = low.where(asian_mask)
    asian_high_day = asian_high_masked.groupby(dates).transform("max")
    asian_low_day = asian_low_masked.groupby(dates).transform("min")

    visible = hours >= BREAK_START
    asian_high = asian_high_day.where(visible)
    asian_low = asian_low_day.where(visible)
    asian_range = asian_high - asian_low

    trend_sma = close.rolling(trend_n, min_periods=trend_n).mean()
    atr = _true_range(df).rolling(atr_n, min_periods=atr_n).mean()

    # Mínimo de cierres de las stop_n barras CERRADAS ANTERIORES a la actual
    # (shift(1) excluye la barra en curso: nunca se compara contra sí misma).
    stop_low = close.rolling(stop_n, min_periods=stop_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_range"] = asian_range
    out["atr"] = atr
    out["range_threshold"] = range_mult * atr
    out["trend_sma"] = trend_sma
    out["stop_low"] = stop_low
    out["hour"] = hours
    return out


def generate_signals(df, asia_n, trend_n, range_mult, atr_n, stop_n):
    ind = indicators(df, asia_n, trend_n, range_mult, atr_n, stop_n)
    close = df["close"]
    hours = ind["hour"]
    dates = pd.Series(df.index.date, index=df.index)

    in_window = (hours >= BREAK_START) & (hours <= BREAK_END)

    # (1) ruptura del máximo de la sesión asiática ya cerrada
    breakout = close > ind["asian_high"]
    # (2) alineado con la deriva de fondo (SMA de cierres)
    aligned_trend = close > ind["trend_sma"]
    # (3) rango asiático estrecho respecto al ATR: aún queda flujo por absorber
    narrow_range = ind["asian_range"] < ind["range_threshold"]

    raw_entry = (in_window & breakout & aligned_trend & narrow_range).fillna(False)

    # Solo una entrada por día: nos quedamos con la primera señal válida.
    cum_per_day = raw_entry.groupby(dates).cumsum()
    entries = raw_entry & (cum_per_day == 1)

    # Salida: cierre forzado en la ventana americana, o corte de pérdidas si
    # el precio cae por debajo del mínimo de las stop_n barras previas.
    forced_exit = hours == EXIT_HOUR
    stop_exit = (close < ind["stop_low"]).fillna(False)
    exits = forced_exit | stop_exit

    return entries, exits