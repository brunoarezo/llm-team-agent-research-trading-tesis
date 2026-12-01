import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "k_comp": (0.3, 1.5, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_rango, n_atr, k_comp, mult_vol, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR y rango de referencia calculados SOLO con barras previas a la actual
    atr_l = true_range.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    high_prev_max = high.shift(1).rolling(n_rango, min_periods=n_rango).max()
    low_prev_min = low.shift(1).rolling(n_rango, min_periods=n_rango).min()
    range_n = high_prev_max - low_prev_min

    breakout_level = high_prev_max
    compression_ratio = range_n / atr_l

    vol_mean = volume.shift(1).rolling(n_atr, min_periods=n_atr).mean()
    volume_ratio = volume / vol_mean

    ma_close = close.shift(1).rolling(n_rango, min_periods=n_rango).mean()

    half_n = max(2, n_rango // 2)
    channel_min = low.shift(1).rolling(half_n, min_periods=half_n).min()

    out = pd.DataFrame(
        {
            "atr": atr_l,
            "range_n": range_n,
            "compression_ratio": compression_ratio,
            "breakout_level": breakout_level,
            "vol_mean": vol_mean,
            "volume_ratio": volume_ratio,
            "ma_close": ma_close,
            "channel_min": channel_min,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, n_atr, k_comp, mult_vol, hold_max):
    ind = indicators(df, n_rango, n_atr, k_comp, mult_vol, hold_max)
    close = df["close"]
    volume = df["volume"]

    # Compresion previa: el rango de las barras ANTERIORES es estrecho frente al ATR previo.
    # No incluye la barra de ruptura, evitando la autocontradiccion (el rango que se expande
    # en la propia barra de ruptura ya no forma parte de la condicion de compresion).
    compresion_previa = ind["compression_ratio"] < k_comp

    # Ruptura: el cierre actual supera el maximo de las n_rango barras previas.
    ruptura = close > ind["breakout_level"]

    # Actividad: volumen de la barra actual muy por encima de la media previa.
    actividad = volume > (mult_vol * ind["vol_mean"])

    entries = (compresion_previa & ruptura & actividad).fillna(False)

    # Salidas: caida bajo la media de cierres previos, o bajo el minimo del canal reciente
    exit_ma = (close < ind["ma_close"]).fillna(False)
    exit_channel = (close < ind["channel_min"]).fillna(False)

    # Salida por tiempo maximo de mantenimiento (causal: solo mira entradas pasadas)
    n = len(df)
    idx_arr = np.arange(n)
    entry_positions_raw = np.where(entries.values, idx_arr, np.nan)
    entry_positions = pd.Series(entry_positions_raw, index=df.index).ffill()
    bars_since_entry = idx_arr - entry_positions.values
    exit_hold = pd.Series(
        np.where(entry_positions.notna().values, bars_since_entry >= hold_max, False),
        index=df.index,
    )

    exits = exit_ma | exit_channel | exit_hold

    return entries, exits