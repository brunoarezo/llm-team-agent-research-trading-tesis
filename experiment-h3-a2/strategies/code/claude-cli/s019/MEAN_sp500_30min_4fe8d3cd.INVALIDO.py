import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_max": (10, 60, "int"),
    "n_vol": (10, 60, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "n_salida": (5, 30, "int"),
}


def indicators(df, n_max, n_vol, k_caida, n_salida):
    close = df["close"]
    low = df["low"]

    # Máximo de cierre de las últimas n_max barras (incluye la barra actual,
    # que ya está cerrada: no es información futura).
    rolling_max = close.rolling(n_max, min_periods=n_max).max()

    # Volatilidad reciente de los retornos, sobre barras ya cerradas.
    returns = close.pct_change()
    vol_std = returns.rolling(n_vol, min_periods=n_vol).std()
    vol_std_safe = vol_std.replace(0.0, np.nan)

    # Caída desde el máximo reciente, normalizada por la volatilidad y
    # escalada por la raíz del horizonte de lookback.
    drawdown_norm = (rolling_max - close) / (vol_std_safe * math.sqrt(n_max))

    # Media móvil usada como referencia de salida.
    sma_salida = close.rolling(n_salida, min_periods=n_salida).mean()

    # Mínimo de la barra anterior, para detectar el freno de la aceleración bajista.
    prev_low = low.shift(1)

    out = pd.DataFrame(
        {
            "rolling_max": rolling_max,
            "vol_std": vol_std,
            "drawdown_norm": drawdown_norm,
            "sma_salida": sma_salida,
            "prev_low": prev_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_max, n_vol, k_caida, n_salida):
    ind = indicators(df, n_max, n_vol, k_caida, n_salida)
    close = df["close"]

    drawdown_norm = ind["drawdown_norm"]
    sma_salida = ind["sma_salida"]
    prev_low = ind["prev_low"]

    caida_profunda = drawdown_norm > k_caida
    freno_bajista = close > prev_low
    entries = (caida_profunda & freno_bajista).fillna(False)

    recuperacion_media = close > sma_salida
    caida_agotada = drawdown_norm < (k_caida / 2.0)
    exits = (recuperacion_media | caida_agotada).fillna(False)

    return entries, exits