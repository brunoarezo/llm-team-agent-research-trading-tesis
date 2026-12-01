import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (1, 5, "int"),                 # barras de 30min que forman el rango de apertura
    "f": (0.02, 0.30, "float"),         # múltiplo de ATR exigido para confirmar la ruptura
    "m": (3, 10, "int"),                # última barra (desde el inicio de sesión) en la que se permite entrar
    "compression_mult": (0.5, 1.5, "float"),  # umbral de compresión = mult * mediana de rangos previos
    "trail_mult": (0.5, 3.0, "float"),  # múltiplo de ATR para el trailing stop
}


def _session_id(df):
    # Una sesión de Tokio == un día natural en el índice de datos.
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, k, f, m, compression_mult, trail_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    session_id = _session_id(df)
    bar_num = df.groupby(session_id).cumcount()

    # ATR(14) causal (usa solo cierre previo y barra actual).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    # Rango de apertura: solo se construye con las primeras k barras de cada sesión.
    # cummax/cummin dentro de la sesión, restringido a esas barras -> nunca usa
    # información de barras posteriores a la actual. Antes de completarse las k
    # barras el valor es parcial (no se usará porque las entradas exigen bar_num >= k);
    # una vez completadas, el ffill propaga el valor final (fijo) hacia adelante.
    is_or_bar = bar_num < k
    raw_high = high.where(is_or_bar)
    raw_low = low.where(is_or_bar)

    or_high = raw_high.groupby(session_id).cummax()
    or_high = or_high.groupby(session_id).ffill()

    or_low = raw_low.groupby(session_id).cummin()
    or_low = or_low.groupby(session_id).ffill()

    or_range = or_high - or_low

    # Valor final del rango de apertura de cada sesión ya completada (se estabiliza
    # desde la barra k-1 en adelante gracias al ffill anterior).
    session_or_final = or_range.groupby(session_id).last()

    # Mediana de las últimas 20 sesiones COMPLETAS, excluyendo la sesión actual
    # mediante shift(1) a nivel de sesión: para la sesión i solo se usan
    # sesiones i-20 .. i-1, nunca la propia sesión i ni sesiones futuras.
    median_or_by_session = session_or_final.rolling(20, min_periods=5).median().shift(1)
    or_median = session_id.map(median_or_by_session)

    compression_threshold = or_median * compression_mult
    breakout_level = or_high + f * atr

    # Trailing stop causal: máximo de "high" desde el inicio de la sesión hasta
    # la barra actual (incluida), nunca usa barras futuras.
    session_high_cummax = high.groupby(session_id).cummax()
    trailing_stop = session_high_cummax - trail_mult * atr

    out = pd.DataFrame(
        {
            "bar_num": bar_num.astype(float),
            "atr": atr,
            "or_high": or_high,
            "or_low": or_low,
            "or_range": or_range,
            "or_range_median": or_median,
            "compression_threshold": compression_threshold,
            "breakout_level": breakout_level,
            "trailing_stop": trailing_stop,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, f, m, compression_mult, trail_mult):
    ind = indicators(df, k, f, m, compression_mult, trail_mult)
    session_id = _session_id(df)
    close = df["close"]

    bar_num = ind["bar_num"]
    or_range = ind["or_range"]
    compression_threshold = ind["compression_threshold"]
    breakout_level = ind["breakout_level"]
    or_low = ind["or_low"]
    trailing_stop = ind["trailing_stop"]

    in_window = (bar_num >= k) & (bar_num < m)
    is_compressed = or_range.notna() & compression_threshold.notna() & (or_range < compression_threshold)
    is_breakout = close > breakout_level

    raw_entries = (in_window & is_compressed & is_breakout).fillna(False)

    # Una sola entrada por sesión: solo se conserva la primera señal True de cada sesión.
    entry_rank = raw_entries.groupby(session_id).cumsum()
    entries = (raw_entries & (entry_rank == 1)).fillna(False)

    session_size = df.groupby(session_id)["close"].transform("size")
    is_last_bar = bar_num == (session_size - 1)

    stop_hit = (close < or_low).fillna(False)
    trailing_hit = (close < trailing_stop).fillna(False)

    exits = (is_last_bar | stop_hit | trailing_hit).fillna(False)

    return entries, exits