import pandas as pd

PARAM_SPACE = {
    "n_dias": (5, 60, "int"),
    "k_umbral": (0.5, 3.0, "float"),
}


def _core(df, n_dias):
    """
    Construye, de forma estrictamente causal, los bloques necesarios para
    detectar el día de negociación y su retorno, sin usar nunca información
    de barras futuras.

    Detección del día: se compara el día de la barra actual con el día de la
    barra ANTERIOR (shift(1), hacia atrás). Esto identifica la PRIMERA barra
    de cada día de forma segura (no requiere ver el futuro).

    A partir de esa detección hacia atrás se construyen, por día, el cierre
    y la hora de la ÚLTIMA barra de cada día (agregados sobre el histórico
    completo), y luego esas series por día se desplazan un día hacia atrás
    (shift(1) en el espacio de "días", no de barras) antes de mapearlas a
    cada fila. De este modo, en cualquier barra del día D solo se usa
    información de días estrictamente anteriores a D (ya cerrados), nunca
    del propio día D en curso ni de días posteriores. Así "hora de cierre
    esperada hoy" y "std de retornos diarios" quedan libres de look-ahead,
    y no dependen de ninguna hora fija parametrizada.
    """
    close = df["close"]
    idx = df.index

    day_id = pd.Series(idx.normalize(), index=idx)
    prev_day_id = day_id.shift(1)
    new_day = day_id.ne(prev_day_id)
    new_day.iloc[0] = False  # la primera barra del histórico no tiene día previo real

    hour = pd.Series(idx.hour, index=idx)

    last_close_by_day = close.groupby(day_id).last()
    last_hour_by_day = hour.groupby(day_id).last()

    # cierre / hora del último día YA CERRADO, conocidos en cualquier barra
    # del día siguiente (shift(1) en espacio de días: hacia atrás, seguro)
    prev_day_close = day_id.map(last_close_by_day.shift(1))
    prev_day_hour = day_id.map(last_hour_by_day.shift(1))

    # proxy causal de "última barra del día": coincide con la hora de cierre
    # observada AYER (dato ya cerrado), no con la hora de cierre de HOY
    is_last_bar = hour == prev_day_hour

    day_return = (close - prev_day_close) / prev_day_close

    # retorno de cada día ya cerrado frente al día anterior, indexado por día
    daily_return_by_day = last_close_by_day.pct_change()
    # std de los n_dias retornos diarios previos a D, disponible ya en D
    # (shift(1) adicional para excluir el propio retorno de D de su ventana)
    daily_std_by_day = daily_return_by_day.rolling(n_dias).std().shift(1)
    daily_std = day_id.map(daily_std_by_day)

    return new_day, is_last_bar, day_return, daily_std


def indicators(df, n_dias, k_umbral):
    new_day, is_last_bar, day_return, daily_std = _core(df, n_dias)

    out = pd.DataFrame(index=df.index)
    out["day_return"] = day_return
    out["daily_std"] = daily_std
    out["threshold"] = -k_umbral * daily_std
    out["is_last_bar"] = is_last_bar.astype(float)
    out["new_day"] = new_day.astype(float)
    return out


def generate_signals(df, n_dias, k_umbral):
    idx = df.index
    new_day, is_last_bar, day_return, daily_std = _core(df, n_dias)

    raw_entry = (
        is_last_bar
        & daily_std.notna()
        & (day_return < -k_umbral * daily_std)
    ).fillna(False)

    # válvula de seguridad: si tras una entrada no aparece salida por cambio
    # de día dentro de 3 días naturales (huecos de datos, festivos largos),
    # se fuerza la salida. Todo construido con transform/shift hacia atrás
    # dentro de cada bloque, por lo que sigue siendo causal.
    event = raw_entry | new_day
    block = event.cumsum()

    ts = pd.Series(idx, index=idx)
    block_start_time = ts.groupby(block).transform("first")
    block_started_by_entry = raw_entry.groupby(block).transform("first")
    elapsed = ts - block_start_time

    forced_candidate = block_started_by_entry & (elapsed >= pd.Timedelta(days=3))
    forced_exit = forced_candidate & ~forced_candidate.groupby(block).shift(
        1, fill_value=False
    )

    entries = raw_entry.astype(bool)
    exits = (new_day | forced_exit).fillna(False).astype(bool)

    return entries, exits