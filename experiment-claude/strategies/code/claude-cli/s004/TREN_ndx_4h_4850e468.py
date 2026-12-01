import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (20, 100, "int"),
    "slope_lag": (5, 40, "int"),
    "vol_window": (5, 30, "int"),
    "vol_ref": (50, 250, "int"),
    "exit_vol_pct": (70.0, 95.0, "float"),
}


def indicators(df, slow_ma, slope_lag, vol_window, vol_ref, exit_vol_pct):
    close = df["close"]

    # Media móvil de plazo medio y su valor rezagado para medir pendiente
    ma = close.rolling(window=slow_ma, min_periods=slow_ma).mean()
    ma_ref = ma.shift(slope_lag)

    # Volatilidad realizada: desviación típica de retornos log de vol_window barras
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

    # Referencia de contracción (mediana) y de expansión (percentil alto)
    # sobre la distribución de la propia volatilidad realizada de vol_ref barras
    vol_median = realized_vol.rolling(window=vol_ref, min_periods=vol_ref).median()
    vol_exit_threshold = realized_vol.rolling(window=vol_ref, min_periods=vol_ref).quantile(
        exit_vol_pct / 100.0
    )

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_ref"] = ma_ref
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_exit_threshold"] = vol_exit_threshold
    return out


def generate_signals(df, slow_ma, slope_lag, vol_window, vol_ref, exit_vol_pct):
    ind = indicators(df, slow_ma, slope_lag, vol_window, vol_ref, exit_vol_pct)
    close = df["close"]

    # Entrada: tendencia de plazo medio alcista (precio y pendiente de la MA)
    # más contracción de volatilidad realizada (por debajo de su mediana)
    trend_up = (close > ind["ma"]) & (ind["ma"] > ind["ma_ref"])
    vol_contracted = ind["realized_vol"] < ind["vol_median"]
    entries = trend_up & vol_contracted

    # Salida: pierde la MA de plazo medio, o la volatilidad realizada
    # se expande por encima de su percentil alto (crash de momentum)
    trend_broken = close < ind["ma"]
    vol_expanded = ind["realized_vol"] > ind["vol_exit_threshold"]
    exits = trend_broken | vol_expanded

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits