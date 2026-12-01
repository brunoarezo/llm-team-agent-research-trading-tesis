import pandas as pd
import numpy as np

PARAM_SPACE = {
    "session_close_hour": (0, 23, "int"),
    "rango_mult": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "sma_n": (5, 80, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, session_close_hour, rango_mult, atr_n, sma_n, hold_bars):
    # Etiqueta de calendario (día de sesión) para cada barra.
    dates = pd.Series(df.index.date, index=df.index)

    # Agregados diarios completos (solo se usan para días YA cerrados).
    daily_high = df.groupby(dates)["high"].max()
    daily_low = df.groupby(dates)["low"].min()
    daily_close = df.groupby(dates)["close"].last()

    # Cierre del día anterior, por día.
    prev_daily_close = daily_close.shift(1)

    # Rango verdadero diario histórico y su media móvil de atr_n días previos,
    # desplazada un día extra para no incluir el día en curso.
    daily_tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_daily_close).abs(),
            (daily_low - prev_daily_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily_atr_avg = daily_tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    # Se proyecta a nivel de barra: cierre del día anterior y ATR medio previo.
    prev_close_map = dates.map(prev_daily_close)
    atr_avg_map = dates.map(daily_atr_avg)

    # Rango verdadero del día EN CURSO, acumulado solo con barras ya cerradas
    # de la sesión (cummax/cummin dentro de cada día = causal).
    day_high_so_far = df.groupby(dates)["high"].cummax()
    day_low_so_far = df.groupby(dates)["low"].cummin()
    true_range_so_far = pd.concat(
        [
            day_high_so_far - day_low_so_far,
            (day_high_so_far - prev_close_map).abs(),
            (day_low_so_far - prev_close_map).abs(),
        ],
        axis=1,
    ).max(axis=1)

    threshold = rango_mult * atr_avg_map
    sma = df["close"].rolling(sma_n, min_periods=sma_n).mean()

    is_close_bar = pd.Series(
        (df.index.hour == session_close_hour).astype(int), index=df.index
    )

    # hold_bars no interviene en el cálculo de indicadores continuos (solo
    # gobierna el límite temporal de la salida en generate_signals), pero se
    # declara aquí para cumplir el contrato de parámetros.
    _ = hold_bars

    out = pd.DataFrame(
        {
            "true_range_so_far": true_range_so_far,
            "atr_avg": atr_avg_map,
            "threshold": threshold,
            "sma": sma,
            "is_close_bar": is_close_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, session_close_hour, rango_mult, atr_n, sma_n, hold_bars):
    ind = indicators(df, session_close_hour, rango_mult, atr_n, sma_n, hold_bars)

    close_bar = ind["is_close_bar"] >= 0.5
    range_ok = ind["true_range_so_far"] < ind["threshold"]
    trend_ok = df["close"] > ind["sma"]

    entries = (close_bar & range_ok & trend_ok).astype(bool)

    n = len(df)
    dates_arr = df.index.date
    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        entry_date = dates_arr[i]
        limit = min(i + hold_bars, n - 1)
        exit_j = limit
        for j in range(i + 1, limit + 1):
            if dates_arr[j] != entry_date:
                exit_j = j
                break
        exits_arr[exit_j] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits