import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 40, "int"),
    "rango_mult": (1.0, 4.0, "float"),
    "tp_atr": (0.2, 3.0, "float"),
    "umbral_tercio": (0.15, 0.45, "float"),
}


def indicators(df, n_rango, rango_mult, tp_atr, umbral_tercio):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- rango de la barra y su media histórica (solo barras pasadas) ---
    bar_range = high - low
    avg_range_prior = bar_range.shift(1).rolling(n_rango, min_periods=n_rango).mean()
    range_ratio = bar_range / avg_range_prior.replace(0.0, np.nan)

    # --- ATR causal (true range sobre barras pasadas, excluye la barra actual) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_rango, min_periods=n_rango).mean().shift(1)

    # --- posición del cierre dentro del rango del día, acumulado hasta la barra actual ---
    day_key = pd.Series(df.index.date, index=df.index)
    day_high_cum = high.groupby(day_key).cummax()
    day_low_cum = low.groupby(day_key).cummin()
    day_span = (day_high_cum - day_low_cum).replace(0.0, np.nan)
    pos_in_range = (close - day_low_cum) / day_span
    pos_in_range = pos_in_range.fillna(0.5)

    # --- detección causal de "última barra conocida de la sesión" ---
    # Se usa el último "hour" observado en el DIA ANTERIOR (ya cerrado) como
    # proxy del horario de cierre esperado para la sesión actual. Nunca se usa
    # el máximo del propio día en curso (eso sería mirar el futuro intradía).
    hour = pd.Series(df.index.hour, index=df.index)
    last_hour_per_day = hour.groupby(day_key).max()  # agregado por día, día ya completo
    # días únicos en orden temporal, para poder desplazar al día anterior
    ordered_days = pd.Index(day_key.unique())
    last_hour_per_day = last_hour_per_day.reindex(ordered_days)
    prev_day_last_hour = last_hour_per_day.shift(1)  # solo información de días previos
    expected_last_hour = day_key.map(prev_day_last_hour)
    hour_diff = hour - expected_last_hour  # 0.0 => barra de cierre esperada de la sesión

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "avg_range_prior": avg_range_prior,
            "range_ratio": range_ratio,
            "atr": atr,
            "pos_in_range": pos_in_range,
            "hour": hour.astype(float),
            "expected_last_hour": expected_last_hour.astype(float),
            "hour_diff": hour_diff.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, rango_mult, tp_atr, umbral_tercio):
    ind = indicators(df, n_rango, rango_mult, tp_atr, umbral_tercio)
    close = df["close"]

    is_session_close_bar = ind["hour_diff"] == 0.0
    cond_pos = ind["pos_in_range"] <= umbral_tercio
    cond_range = ind["range_ratio"] > rango_mult

    entries = (is_session_close_bar & cond_pos & cond_range).fillna(False)

    # Salida base: cierre de la 2da barra tras la entrada (bar+2), que da
    # margen para una salida "anticipada" en la 1ra barra de la sesión
    # siguiente (bar+1) si el retorno acumulado ya superó tp_atr * ATR.
    # Todo se construye con shift() sobre valores ya conocidos (pasado),
    # nunca con shift negativo ni agregados de ventana completa.
    entries_shift1 = entries.shift(1).fillna(False)  # esta barra es bar+1 de una entrada
    entries_shift2 = entries.shift(2).fillna(False)  # esta barra es bar+2 de una entrada

    entry_close = close.shift(1)   # cierre de la barra de entrada, visto desde bar+1
    entry_atr = ind["atr"].shift(1)  # ATR vigente en la barra de entrada, visto desde bar+1

    ret_since_entry = close - entry_close
    tp_hit_at_bar1 = entries_shift1 & (ret_since_entry >= (tp_atr * entry_atr))

    exits = (entries_shift1 & tp_hit_at_bar1) | entries_shift2
    exits = exits.fillna(False)

    return entries, exits