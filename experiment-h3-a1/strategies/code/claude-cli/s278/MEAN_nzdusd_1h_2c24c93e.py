import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_window": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "vol_pct_bajo": (0.05, 0.40, "float"),
    "hold_max": (5, 60, "int"),
}

# Ventana fija (no libre) para el percentil de volumen, tal y como fija la idea.
_VOL_LOOKBACK = 250
_VOL_MIN_PERIODS = 50


def indicators(df, ma_window, k_sigma, vol_pct_bajo, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Media y desviación móviles del cierre (causales: solo datos hasta la barra actual).
    ma = close.rolling(window=ma_window, min_periods=ma_window).mean()
    std = close.rolling(window=ma_window, min_periods=ma_window).std()
    lower_band = ma - k_sigma * std

    # Umbral de volumen "bajo": percentil vol_pct_bajo de los últimos 250 valores,
    # calculado de forma causal (rolling termina en la barra actual).
    vol_threshold = volume.rolling(
        window=_VOL_LOOKBACK, min_periods=_VOL_MIN_PERIODS
    ).quantile(vol_pct_bajo)

    # La decisión se toma con la barra ANTERIOR ya cerrada (nunca con la barra actual
    # en curso), así que se exponen también las versiones desplazadas un periodo.
    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)
    ma_prev = ma.shift(1)
    lower_band_prev = lower_band.shift(1)
    vol_prev = volume.shift(1)
    vol_threshold_prev = vol_threshold.shift(1)

    out = pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "lower_band": lower_band,
            "vol_threshold": vol_threshold,
            "close_prev1": close_prev1,
            "close_prev2": close_prev2,
            "ma_prev": ma_prev,
            "lower_band_prev": lower_band_prev,
            "vol_prev": vol_prev,
            "vol_threshold_prev": vol_threshold_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_window, k_sigma, vol_pct_bajo, hold_max):
    ind = indicators(df, ma_window, k_sigma, vol_pct_bajo, hold_max)

    close_prev1 = ind["close_prev1"]
    close_prev2 = ind["close_prev2"]
    ma_prev = ind["ma_prev"]
    lower_band_prev = ind["lower_band_prev"]
    vol_prev = ind["vol_prev"]
    vol_threshold_prev = ind["vol_threshold_prev"]

    # Entrada: cierre de la barra anterior por debajo de media - k_sigma*sigma,
    # volumen de esa misma barra anómalamente bajo, y desplazamiento aún vivo
    # (el cierre anterior es menor que el que lo precede).
    cond_band = close_prev1 < lower_band_prev
    cond_vol = vol_prev < vol_threshold_prev
    cond_momentum = close_prev1 < close_prev2

    entries = (cond_band & cond_vol & cond_momentum).fillna(False)

    # Salida por reversión: el cierre de la barra anterior vuelve a superar la media móvil.
    cross_exit = (close_prev1 > ma_prev).fillna(False)

    # Salida por tiempo: nº de barras desde la última señal de entrada (cálculo causal,
    # solo usa índices pasados o el actual, sin mirar al futuro).
    n = len(df)
    idx_array = np.arange(n)
    entry_positions = np.where(entries.values, idx_array, -1)
    last_entry_idx = np.maximum.accumulate(entry_positions)
    bars_since_entry = np.where(
        last_entry_idx >= 0, idx_array - last_entry_idx, np.iinfo(np.int64).max
    )
    time_exit = pd.Series(bars_since_entry >= hold_max, index=df.index)

    exits = (cross_exit | time_exit).fillna(False)

    return entries, exits