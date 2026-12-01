import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_period": (60, 200, "int"),
    "slope_lookback": (10, 60, "int"),
    "vol_window": (10, 60, "int"),
    "vol_median_window": (100, 400, "int"),
    "vol_ratio_threshold": (1.5, 4.0, "float"),
}


def indicators(df, sma_period, slope_lookback, vol_window, vol_median_window, vol_ratio_threshold):
    close = df["close"]

    # Media móvil larga (proxy de tendencia)
    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()

    # Valor de la media hace `slope_lookback` barras, para medir pendiente
    sma_ref = sma.shift(slope_lookback)
    slope = sma - sma_ref

    # Volatilidad realizada de corto plazo sobre retornos logarítmicos
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

    # Mediana de esa volatilidad sobre una ventana larga (régimen "normal")
    vol_median = realized_vol.rolling(window=vol_median_window, min_periods=vol_median_window).median()

    # Ratio de pánico: volatilidad actual vs. su mediana histórica reciente
    vol_ratio = realized_vol / vol_median

    out = pd.DataFrame(
        {
            "sma": sma,
            "sma_ref": sma_ref,
            "slope": slope,
            "realized_vol": realized_vol,
            "vol_median": vol_median,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_period, slope_lookback, vol_window, vol_median_window, vol_ratio_threshold):
    ind = indicators(df, sma_period, slope_lookback, vol_window, vol_median_window, vol_ratio_threshold)
    close = df["close"]

    price_above_sma = (close > ind["sma"]).fillna(False)
    slope_positive = (ind["slope"] > 0).fillna(False)

    # Condición de tendencia: precio por encima de la media Y media con pendiente positiva
    trend_condition = price_above_sma & slope_positive

    # Entrada solo en el cruce de falso a verdadero (reenganche por transición)
    trend_condition_prev = trend_condition.shift(1).fillna(False)
    entries = trend_condition & (~trend_condition_prev)

    # Salida por ruptura de la media...
    price_below_sma = (close < ind["sma"]).fillna(False)
    # ...o por régimen de pánico (volatilidad muy por encima de su mediana histórica)
    panic_regime = (ind["vol_ratio"] > vol_ratio_threshold).fillna(False)

    exits = price_below_sma | panic_regime

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits