import pandas as pd

PARAM_SPACE = {
    "or_bars": (2, 8, "int"),
    "compress_mult": (0.3, 1.5, "float"),
    "target_mult": (0.5, 3.0, "float"),
    "compress_lookback": (10, 30, "int"),
    "vol_lookback": (10, 30, "int"),
}


def indicators(df, or_bars, compress_mult, target_mult, compress_lookback, vol_lookback):
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Clave de agrupación por día natural (derivada del índice, no de datos futuros).
    day = pd.Series(df.index.date, index=df.index)

    # Posición de cada barra dentro de su día (0-based), estrictamente causal:
    # cumcount solo mira hacia atrás dentro del propio día.
    bar_in_day = high.groupby(day).cumcount()

    # Máximo/mínimo "expanding" intradía: en cada barra solo usa esa barra y las
    # anteriores del mismo día, nunca barras futuras.
    expanding_high = high.groupby(day).transform(lambda s: s.expanding().max())
    expanding_low = low.groupby(day).transform(lambda s: s.expanding().min())

    # El rango de apertura queda fijado en la barra (or_bars - 1): a partir de ahí
    # se "congela" con ffill, que solo propaga valores pasados hacia el futuro,
    # nunca al revés. Antes de esa barra el rango es NaN (no existe todavía).
    freeze_mask = bar_in_day == (or_bars - 1)
    or_high = expanding_high.where(freeze_mask).groupby(day).ffill()
    or_low = expanding_low.where(freeze_mask).groupby(day).ffill()

    or_amp = or_high - or_low

    # Amplitud diaria del rango de apertura: un valor por día (constante intradía
    # tras congelarse). Para la media de compresión se usa rolling + shift(1) sobre
    # la serie diaria, de modo que el día en curso NUNCA entra en su propio promedio:
    # solo se comparan contra los compress_lookback días anteriores ya cerrados.
    daily_amp = or_amp.groupby(day).last()
    daily_amp_avg_past = daily_amp.rolling(
        compress_lookback, min_periods=compress_lookback
    ).mean().shift(1)
    or_amp_avg_past = day.map(daily_amp_avg_past)

    # Mediana de volumen de las barras ANTERIORES (shift(1) excluye la barra actual).
    vol_median_past = volume.rolling(vol_lookback, min_periods=vol_lookback).median().shift(1)

    target_level = or_high + target_mult * or_amp

    return pd.DataFrame(
        {
            "or_high": or_high,
            "or_low": or_low,
            "or_amp": or_amp,
            "or_amp_avg_past": or_amp_avg_past,
            "vol_median_past": vol_median_past,
            "target_level": target_level,
        },
        index=df.index,
    )


def generate_signals(df, or_bars, compress_mult, target_mult, compress_lookback, vol_lookback):
    ind = indicators(df, or_bars, compress_mult, target_mult, compress_lookback, vol_lookback)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    day = pd.Series(df.index.date, index=df.index)
    bar_in_day = close.groupby(day).cumcount()
    day_bar_count = close.groupby(day).transform("count")
    is_last_bar_of_day = bar_in_day == (day_bar_count - 1)

    # Solo se opera en barras posteriores a la formación del rango de apertura.
    range_established = bar_in_day > (or_bars - 1)

    compression_ok = ind["or_amp"] < (compress_mult * ind["or_amp_avg_past"])
    breakout = close > ind["or_high"]
    vol_ok = volume > ind["vol_median_past"]

    valid_data = (
        ind["or_high"].notna()
        & ind["or_amp_avg_past"].notna()
        & ind["vol_median_past"].notna()
    )

    entries = range_established & breakout & compression_ok & vol_ok & valid_data
    entries = entries.fillna(False)

    stop_hit = low <= ind["or_low"]
    target_hit = high >= ind["target_level"]
    exits = (is_last_bar_of_day | stop_hit | target_hit) & ind["or_low"].notna()
    exits = exits.fillna(False)

    return entries, exits