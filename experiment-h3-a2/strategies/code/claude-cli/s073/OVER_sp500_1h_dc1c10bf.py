import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (5, 60, "int"),
    "umbral_caida": (0.2, 5.0, "float"),
    "hold_bars": (4, 30, "int"),
}

# Horas fijas (UTC) que delimitan la sesión de contado americana.
# No son parámetros libres: son la definición del "tramo overnight" que la
# estrategia captura, y no afectan al backtest de forma optimizable.
CASH_OPEN_HOUR = 14   # barra que cubre la apertura de contado (~13:30-14:30 UTC)
CASH_CLOSE_HOUR = 20  # barra que cubre el cierre de contado (~20:00-21:00 UTC)


def indicators(df, n_tendencia, umbral_caida, hold_bars):
    close = df["close"]

    # Media móvil de tendencia sobre cierres ya conocidos (backward-looking).
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    hours = df.index.hour
    dias = df.index.normalize()

    is_open_bar = pd.Series(hours == CASH_OPEN_HOUR, index=df.index)
    is_close_bar = pd.Series(hours == CASH_CLOSE_HOUR, index=df.index)

    # Precio de arranque de contado del día, propagado hacia adelante SOLO
    # dentro del mismo día y solo con información ya observada (ffill no usa
    # valores futuros: para cada fila toma el último valor conocido hasta esa
    # fila inclusive).
    precio_apertura_contado = close.where(is_open_bar)
    precio_apertura_contado = precio_apertura_contado.groupby(dias).ffill()

    retorno_sesion_pct = (close - precio_apertura_contado) / precio_apertura_contado * 100.0

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["retorno_sesion_pct"] = retorno_sesion_pct
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    return out


def generate_signals(df, n_tendencia, umbral_caida, hold_bars):
    ind = indicators(df, n_tendencia, umbral_caida, hold_bars)

    close = df["close"].to_numpy()
    sma = ind["sma_tendencia"].to_numpy()
    retorno_sesion_pct = ind["retorno_sesion_pct"].to_numpy()
    is_open_bar = ind["is_open_bar"].to_numpy()
    is_close_bar = ind["is_close_bar"].to_numpy()

    valid = ~np.isnan(sma) & ~np.isnan(retorno_sesion_pct)

    # Condición de entrada candidata: barra de cierre de contado, cierre por
    # encima de la media de tendencia y sin liquidación previa severa.
    entry_condition = (
        is_close_bar
        & valid
        & (close > sma)
        & (retorno_sesion_pct > -umbral_caida)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            # Salida en la apertura de contado siguiente, o por límite de
            # barras (hold_bars) si el corte natural no ha aparecido todavía.
            if is_open_bar[i] or bars_in_trade >= hold_bars:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

        if (not in_position) and entry_condition[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s