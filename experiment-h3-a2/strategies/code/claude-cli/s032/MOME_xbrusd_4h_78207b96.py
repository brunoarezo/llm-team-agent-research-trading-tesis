import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_mom": (30, 200, "int"),
    "n_vol": (10, 60, "int"),
    "vol_max": (0.5, 2.5, "float"),
    "stop_atr": (1.0, 6.0, "float"),
}


def indicators(df, n_mom, n_vol, vol_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las últimas n_mom barras cerradas (sin adelanto de datos)
    mom_return = close / close.shift(n_mom) - 1.0

    # Media móvil de n_mom barras
    sma_mom = close.rolling(window=n_mom, min_periods=n_mom).mean()

    # Volatilidad realizada: desviación estándar de los retornos log de n_vol barras
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    # Mediana de esa volatilidad sobre n_mom barras, para no perseguir el impulso ya recorrido
    vol_median = realized_vol.rolling(window=n_mom, min_periods=n_mom).median()

    # ATR (True Range) de n_vol barras, causal
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_vol, min_periods=n_vol).mean()

    # Pico de cierre reciente (proxy causal del máximo alcanzado durante una operación en curso)
    rolling_peak = close.rolling(window=n_mom, min_periods=n_mom).max()
    stop_level = rolling_peak - stop_atr * atr

    out = pd.DataFrame(
        {
            "mom_return": mom_return,
            "sma_mom": sma_mom,
            "realized_vol": realized_vol,
            "vol_median": vol_median,
            "atr": atr,
            "rolling_peak": rolling_peak,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_mom, n_vol, vol_max, stop_atr):
    ind = indicators(df, n_mom, n_vol, vol_max, stop_atr)
    close = df["close"]

    valid = (
        ind["mom_return"].notna()
        & ind["sma_mom"].notna()
        & ind["realized_vol"].notna()
        & ind["vol_median"].notna()
        & ind["atr"].notna()
        & ind["rolling_peak"].notna()
    )

    entries = (
        valid
        & (ind["mom_return"] > 0.0)
        & (close > ind["sma_mom"])
        & (ind["realized_vol"] < vol_max * ind["vol_median"])
    )

    exits = valid & (
        (ind["mom_return"] < 0.0)
        | (close < ind["sma_mom"])
        | (close < ind["stop_level"])
    )
    exits = exits.fillna(False)
    entries = entries.fillna(False)

    return entries, exits