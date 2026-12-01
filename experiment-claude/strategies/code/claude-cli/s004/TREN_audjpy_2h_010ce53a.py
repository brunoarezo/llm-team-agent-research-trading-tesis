import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (20, 100, "int"),
    "slope_lag": (5, 40, "int"),
    "entry_window": (5, 40, "int"),
    "exit_window": (5, 40, "int"),
}


def indicators(df, slow_ma, slope_lag, entry_window, exit_window):
    close = df["close"]

    # Media móvil de horizonte medio que define el régimen de tendencia.
    slow_ma_series = close.rolling(window=slow_ma, min_periods=slow_ma).mean()

    # Valor de la media lenta hace `slope_lag` barras, para medir su pendiente
    # sin usar información futura (solo desplazamiento hacia atrás).
    slow_ma_lag = slow_ma_series.shift(slope_lag)
    slope = slow_ma_series - slow_ma_lag

    # Canal de ruptura para la entrada: máximo de las `entry_window` barras
    # PREVIAS (excluye la barra actual mediante shift(1)).
    entry_high = close.rolling(window=entry_window, min_periods=entry_window).max().shift(1)

    # Canal de ruptura para la salida: mínimo de las `exit_window` barras
    # PREVIAS (excluye la barra actual mediante shift(1)).
    exit_low = close.rolling(window=exit_window, min_periods=exit_window).min().shift(1)

    out = pd.DataFrame(
        {
            "slow_ma": slow_ma_series,
            "slow_ma_lag": slow_ma_lag,
            "slope": slope,
            "entry_high": entry_high,
            "exit_low": exit_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, slow_ma, slope_lag, entry_window, exit_window):
    ind = indicators(df, slow_ma, slope_lag, entry_window, exit_window)
    close = df["close"]

    # Régimen alcista: cierre por encima de la media lenta y pendiente positiva.
    bullish_regime = (close > ind["slow_ma"]) & (ind["slope"] > 0)

    # Entrada: dentro del régimen alcista, ruptura del máximo reciente.
    breakout_entry = close > ind["entry_high"]
    entries = (bullish_regime & breakout_entry).fillna(False).astype(bool)

    # Salida: ruptura a la baja del mínimo reciente, o pérdida del régimen alcista.
    breakdown_exit = close < ind["exit_low"]
    regime_broken = close < ind["slow_ma"]
    exits = (breakdown_exit | regime_broken).fillna(False).astype(bool)

    return entries, exits