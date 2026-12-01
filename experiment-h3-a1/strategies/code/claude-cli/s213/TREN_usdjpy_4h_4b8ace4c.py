import pandas as pd

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "sma_long": (30, 150, "int"),
    "sma_fast": (5, 30, "int"),
    "slope_lag": (3, 20, "int"),
}


def indicators(df, donchian_n, sma_long, sma_fast, slope_lag):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian calculado hasta la barra cerrada anterior
    # (se excluye la barra actual para que la ruptura sea alcanzable).
    donchian_high = high.rolling(donchian_n).max().shift(1)
    donchian_low = low.rolling(donchian_n).min().shift(1)

    # Media larga también evaluada con la barra cerrada anterior.
    sma_long_series = close.rolling(sma_long).mean().shift(1)
    slope = sma_long_series - sma_long_series.shift(slope_lag)

    # Media rápida usada tal cual para detectar el cruce de salida.
    sma_fast_series = close.rolling(sma_fast).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low": donchian_low,
            "sma_long": sma_long_series,
            "sma_fast": sma_fast_series,
            "slope": slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, sma_long, sma_fast, slope_lag):
    ind = indicators(df, donchian_n, sma_long, sma_fast, slope_lag)
    close = df["close"]

    donchian_high = ind["donchian_high"]
    donchian_low = ind["donchian_low"]
    sma_long_series = ind["sma_long"]
    sma_fast_series = ind["sma_fast"]
    slope = ind["slope"]

    # Entrada: ruptura del canal + tendencia alcista de la media larga,
    # todo referido a la barra cerrada anterior.
    entries_raw = (
        (close > donchian_high)
        & (close > sma_long_series)
        & (slope > 0)
    )
    entries = entries_raw.fillna(False)

    # Salida: cruce a la baja de la media rápida, o ruptura del canal
    # inferior, lo que ocurra primero.
    cross_below_fast = (close < sma_fast_series) & (
        close.shift(1) >= sma_fast_series.shift(1)
    )
    below_channel = close < donchian_low
    exits_raw = cross_below_fast | below_channel
    exits = exits_raw.fillna(False)

    return entries.astype(bool), exits.astype(bool)