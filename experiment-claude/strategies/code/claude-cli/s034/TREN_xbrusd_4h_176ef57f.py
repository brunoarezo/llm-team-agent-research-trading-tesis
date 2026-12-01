import pandas as pd

PARAM_SPACE = {
    "n_rapida": (10, 50, "int"),
    "n_lenta": (50, 150, "int"),
    "n_vol": (10, 40, "int"),
    "pct_vol": (0.5, 0.95, "float"),
}


def indicators(df, n_rapida, n_lenta, n_vol, pct_vol):
    close = df["close"]
    low = df["low"]

    # Medias móviles sobre barras cerradas (causales)
    sma_rapida = close.rolling(window=n_rapida, min_periods=n_rapida).mean()
    sma_lenta = close.rolling(window=n_lenta, min_periods=n_lenta).mean()

    # Volatilidad realizada de los retornos sobre n_vol barras
    retornos = close.pct_change()
    vol_real = retornos.rolling(window=n_vol, min_periods=n_vol).std()

    # Percentil móvil de esa volatilidad, calculado sobre una ventana larga
    # (escala con n_lenta pero nunca por debajo de 250 barras) para no
    # comparar contra información futura ni contra la serie completa.
    ventana_larga = max(n_lenta * 4, 250)
    vol_umbral = vol_real.rolling(
        window=ventana_larga, min_periods=ventana_larga
    ).quantile(pct_vol)

    # Nivel de stop: mínimo de las n_rapida barras previas (no incluye la
    # barra actual, evita usar el propio mínimo del cierre que se evalúa)
    stop_nivel = low.rolling(window=n_rapida, min_periods=n_rapida).min().shift(1)

    out = pd.DataFrame(
        {
            "sma_rapida": sma_rapida,
            "sma_lenta": sma_lenta,
            "vol_real": vol_real,
            "vol_umbral": vol_umbral,
            "stop_nivel": stop_nivel,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rapida, n_lenta, n_vol, pct_vol):
    ind = indicators(df, n_rapida, n_lenta, n_vol, pct_vol)

    cruce_alcista = ind["sma_rapida"] > ind["sma_lenta"]
    cruce_bajista = ind["sma_rapida"] < ind["sma_lenta"]
    vol_no_extrema = ind["vol_real"] < ind["vol_umbral"]

    entries = (cruce_alcista & vol_no_extrema).fillna(False)
    exits = (cruce_bajista | (df["close"] < ind["stop_nivel"])).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits