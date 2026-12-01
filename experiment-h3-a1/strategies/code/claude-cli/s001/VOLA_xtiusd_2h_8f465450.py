import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_period": (10, 40, "int"),         # periodo de bandas de Bollinger, SMA de salida y máximo de ruptura
    "bb_mult": (1.2, 3.2, "float"),      # multiplicador de desviación estándar de las bandas de Bollinger
    "compression_pct": (5.0, 30.0, "float"),  # percentil de compresión del ancho de banda (decil inferior ~10)
    "atr_mult": (1.0, 4.0, "float"),     # múltiplo de ATR(14) para el stop desde el precio de entrada
    "max_bars_stall": (10, 60, "int"),   # barras sin nuevo máximo desde la entrada antes de salir
}

# Constantes fijas, tal como las especifica la idea (no son parámetros libres)
_ATR_PERIOD = 14
_VOL_MA_PERIOD = 20
_BBW_LOOKBACK = 100


def indicators(df, n_period, bb_mult, compression_pct, atr_mult, max_bars_stall):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Bandas de Bollinger sobre N barras
    sma = close.rolling(n_period, min_periods=n_period).mean()
    std = close.rolling(n_period, min_periods=n_period).std()
    upper_band = sma + bb_mult * std
    lower_band = sma - bb_mult * std

    # Ancho de banda normalizado por precio (mide compresión)
    bb_width = (upper_band - lower_band) / close

    # Percentil del ancho de banda dentro de las últimas 100 barras (causal: usa solo
    # la ventana que termina en la barra actual, sin mirar hacia adelante)
    def _pct_rank(x):
        current = x[-1]
        return (x <= current).mean()

    bb_width_pctile = bb_width.rolling(
        _BBW_LOOKBACK, min_periods=_BBW_LOOKBACK
    ).apply(_pct_rank, raw=True)

    # Máximo de las últimas N barras PREVIAS a la actual (ruptura de rango, causal)
    rolling_high_prior = high.rolling(n_period, min_periods=n_period).max().shift(1)

    # ATR de 14 barras (fijo, según la idea)
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    # Media de volumen de 20 barras (fija, según la idea)
    vol_ma = volume.rolling(_VOL_MA_PERIOD, min_periods=_VOL_MA_PERIOD).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["upper_band"] = upper_band
    out["lower_band"] = lower_band
    out["bb_width"] = bb_width
    out["bb_width_pctile"] = bb_width_pctile
    out["rolling_high_prior"] = rolling_high_prior
    out["atr"] = atr
    out["vol_ma"] = vol_ma
    out["true_range"] = true_range
    return out


def generate_signals(df, n_period, bb_mult, compression_pct, atr_mult, max_bars_stall):
    ind = indicators(df, n_period, bb_mult, compression_pct, atr_mult, max_bars_stall)

    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    sma = ind["sma"]
    upper_band = ind["upper_band"]
    bb_width_pctile = ind["bb_width_pctile"]
    rolling_high_prior = ind["rolling_high_prior"]
    atr = ind["atr"]
    vol_ma = ind["vol_ma"]

    # Condición de disparo: compresión previa + ruptura de la banda superior y del rango
    # + confirmación de volumen. Todo calculado con datos hasta la barra actual.
    raw_entry = (
        (bb_width_pctile <= (compression_pct / 100.0))
        & (close > upper_band)
        & (close > rolling_high_prior)
        & (volume > vol_ma)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_v = close.to_numpy()
    low_v = low.to_numpy()
    sma_v = sma.to_numpy()
    atr_v = atr.to_numpy()
    raw_entry_v = raw_entry.to_numpy()

    in_position = False
    stop_level = np.nan
    highest_since_entry = np.nan
    bars_since_new_high = 0

    for i in range(n):
        if not in_position:
            if raw_entry_v[i] and not np.isnan(atr_v[i]) and not np.isnan(sma_v[i]):
                in_position = True
                entries[i] = True
                entry_price = close_v[i]
                stop_level = entry_price - atr_mult * atr_v[i]
                highest_since_entry = close_v[i]
                bars_since_new_high = 0
        else:
            if close_v[i] > highest_since_entry:
                highest_since_entry = close_v[i]
                bars_since_new_high = 0
            else:
                bars_since_new_high += 1

            hit_stop = low_v[i] <= stop_level
            below_sma = close_v[i] < sma_v[i]
            stalled = bars_since_new_high >= max_bars_stall

            if hit_stop or below_sma or stalled:
                exits[i] = True
                in_position = False
                stop_level = np.nan
                highest_since_entry = np.nan
                bars_since_new_high = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s