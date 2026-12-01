import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (40, 200, "int"),   # media larga que define la estructura alcista
    "band_ma": (10, 40, "int"),     # ventana de la banda de desviación de corto plazo
    "band_k": (1.0, 3.0, "float"),  # multiplicador de desviación típica de la banda
    "hold_max": (3, 20, "int"),     # barras máximas en posición (tiempo de reversión esperado)
}


def indicators(df, trend_ma, band_ma, band_k, hold_max):
    close = df["close"]

    trend_sma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()
    band_sma = close.rolling(window=band_ma, min_periods=band_ma).mean()
    band_std = close.rolling(window=band_ma, min_periods=band_ma).std()
    lower_band = band_sma - band_k * band_std

    out = pd.DataFrame(index=df.index)
    out["trend_sma"] = trend_sma
    out["band_sma"] = band_sma
    out["band_std"] = band_std
    out["lower_band"] = lower_band
    out["dist_to_lower"] = close - lower_band
    return out


def generate_signals(df, trend_ma, band_ma, band_k, hold_max):
    close = df["close"]
    ind = indicators(df, trend_ma, band_ma, band_k, hold_max)

    trend_sma = ind["trend_sma"]
    band_sma = ind["band_sma"]
    lower_band = ind["lower_band"]

    prev_close = close.shift(1)

    cond_trend_up = close > trend_sma
    cond_below_band = close < lower_band
    cond_turn = close >= prev_close

    entries = (cond_trend_up & cond_below_band & cond_turn).fillna(False)

    # Barras transcurridas desde la última señal de entrada (solo con
    # información pasada: forward-fill del índice de barra en que ocurrió
    # la entrada, sin usar shift negativo ni datos futuros).
    n = len(df)
    bar_idx = pd.Series(np.arange(n), index=df.index)
    entry_bar = pd.Series(np.where(entries.values, bar_idx.values, np.nan), index=df.index)
    entry_bar_ffill = entry_bar.ffill()
    bars_since_entry = bar_idx - entry_bar_ffill
    hold_exit = (bars_since_entry >= hold_max) & entry_bar_ffill.notna()

    cross_back_above_band = close > band_sma
    lose_trend = close < trend_sma

    exits = (cross_back_above_band | hold_exit | lose_trend).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits