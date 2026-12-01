import pandas as pd

PARAM_SPACE = {
    "umbral_ret": (0.0005, 0.006, "float"),  # debilidad mínima del USD vs cierre NY previo (0.05%-0.6%)
    "ma_n": (5, 60, "int"),                  # ventana de la media móvil de tendencia
    "hold_bars": (1, 8, "int"),              # barras de 30min que se mantiene la posición
    "sl_pct": (0.001, 0.01, "float"),        # stop loss como fracción del precio de entrada
    "fix_hour": (7, 11, "int"),              # hora (en el huso del feed) de la barra que cubre la fijación de Tokio
}


def indicators(df, umbral_ret, ma_n, hold_bars, sl_pct, fix_hour):
    close = df["close"]

    # Media móvil de tendencia (usa solo barras pasadas hasta la actual)
    ma = close.rolling(window=int(ma_n), min_periods=int(ma_n)).mean()

    # Cierre de la sesión previa (aprox. cierre de NY del día anterior):
    # se calcula por día y se traslada hacia adelante solo con información
    # de días ya completados (shift(1) sobre la serie diaria + ffill causal).
    daily_close = close.resample("1D").last().dropna()
    prev_day_close = daily_close.shift(1)
    prev_close = prev_day_close.reindex(df.index, method="ffill")

    ret_from_prev_close = (close - prev_close) / prev_close

    # Barra que cubre la ventana de fijación de Tokio (abre en fix_hour:30,
    # por lo que su rango 30min contiene el corte de las 9:55 si fix_hour=9).
    is_fix_bar = (df.index.hour == int(fix_hour)) & (df.index.minute == 30)
    is_fix_bar = pd.Series(is_fix_bar, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "close": close,
            "ma": ma,
            "prev_close": prev_close,
            "ret_from_prev_close": ret_from_prev_close,
            "is_fix_bar": is_fix_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_ret, ma_n, hold_bars, sl_pct, fix_hour):
    ind = indicators(df, umbral_ret, ma_n, hold_bars, sl_pct, fix_hour)
    close = df["close"]

    is_fix_bar = ind["is_fix_bar"] > 0.5

    # Condición (a): el dólar llega debilitado a la ventana de fijación
    # (retorno negativo respecto al cierre de NY previo, más allá del umbral).
    weak_dollar = ind["ret_from_prev_close"] <= -umbral_ret

    # Condición (b): no estamos dentro de un desplome estructural del dólar,
    # el precio sigue por encima de su media de tendencia.
    above_ma = close > ind["ma"]

    entries = (is_fix_bar & weak_dollar & above_ma).fillna(False)

    # Salida por tiempo: hold_bars barras de 30min después de la entrada.
    # shift() positivo solo mira hacia atrás -> no usa información futura.
    time_exit = entries.shift(int(hold_bars), fill_value=False)

    # Salida anticipada: el precio recupera el cierre de NY previo.
    # Por construcción es mutuamente excluyente con weak_dollar en la propia
    # barra de entrada (ret_from_prev_close <= -umbral implica close < prev_close),
    # por lo que no cierra la posición en la misma barra en que se abre.
    recovered = (close >= ind["prev_close"]).fillna(False)

    # Stop loss: se referencia al último precio de entrada conocido,
    # propagado hacia adelante de forma causal (ffill solo usa el pasado).
    entry_price = close.where(entries).ffill()
    stop_hit = ((close - entry_price) / entry_price <= -sl_pct).fillna(False)

    exits = (time_exit | recovered | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits