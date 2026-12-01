import pandas as pd


PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "k_entry": (0.1, 1.0, "float"),
    "k_exit": (-0.75, 0.75, "float"),
}


def _daily_context(df, atr_period):
    """
    Construye, sin usar información futura, tres series diarias:
      - day_open:   precio de apertura de la sesión del día
      - atr_prev:   ATR(atr_period) calculado con datos hasta el cierre
                     del día ANTERIOR (nunca incluye el día en curso)
    Ambas se devuelven mapeadas sobre el índice intradía original.
    """
    date = df.index.normalize()

    daily_open = df["open"].groupby(date).first()
    daily_high = df["high"].groupby(date).max()
    daily_low = df["low"].groupby(date).min()
    daily_close = df["close"].groupby(date).last()

    prev_close = daily_close.shift(1)
    true_range = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()
    # El ATR utilizable durante el día D es el calculado al cierre de D-1:
    atr_prev = atr.shift(1)

    day_open_intraday = pd.Series(date.map(daily_open), index=df.index, dtype=float)
    atr_prev_intraday = pd.Series(date.map(atr_prev), index=df.index, dtype=float)

    return date, day_open_intraday, atr_prev_intraday


def indicators(df, atr_period, k_entry, k_exit):
    date, day_open, atr_prev = _daily_context(df, atr_period)

    displacement = df["close"] - day_open
    displacement_atr = displacement / atr_prev

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["atr_prev"] = atr_prev
    out["displacement"] = displacement
    out["displacement_atr"] = displacement_atr
    out["entry_threshold"] = day_open + k_entry * atr_prev
    out["exit_threshold"] = day_open - k_exit * atr_prev
    return out


def generate_signals(df, atr_period, k_entry, k_exit):
    date, day_open, atr_prev = _daily_context(df, atr_period)
    date_series = pd.Series(date, index=df.index)

    entry_level = day_open + k_entry * atr_prev
    exit_level = day_open - k_exit * atr_prev

    # Disparo de ruptura: cierre de la barra por encima del umbral de entrada.
    raw_entry_trigger = (df["close"] > entry_level).fillna(False)

    # Solo la PRIMERA barra del día que cumple la condición genera entrada.
    entry_rank = raw_entry_trigger.groupby(date_series).cumsum()
    entries = raw_entry_trigger & (entry_rank == 1)

    # Salida por retroceso: el cierre cae por debajo del umbral de salida.
    retrace_exit = (df["close"] < exit_level).fillna(False)

    # Salida forzosa al cierre de la última barra de cada sesión diaria.
    bar_position = pd.Series(1, index=df.index).groupby(date_series).cumcount()
    bar_count = pd.Series(1, index=df.index).groupby(date_series).transform("count")
    session_close = bar_position == (bar_count - 1)

    exits = retrace_exit | session_close

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits