import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_horas": (1, 4, "int"),
    "umbral_atr": (0.25, 2.0, "float"),
    "hold_bars": (1, 8, "int"),
    "atr_len": (10, 150, "int"),
}


def indicators(df, ventana_horas, umbral_atr, hold_bars, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # ATR causal (sin centrar, sin mirar el futuro)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Franja de Sídney sin solapamiento: ~21:00 GMT en adelante, extensible
    start_hour = 21
    hour = pd.Series(df.index.hour, index=df.index)
    hours_from_start = (hour - start_hour) % 24
    in_window = hours_from_start < ventana_horas

    # Identificador de cada ocurrencia de la franja (incrementa al abrir una nueva ventana)
    window_start_flag = in_window & (~in_window.shift(1, fill_value=False))
    window_id = window_start_flag.cumsum()
    window_id_masked = window_id.where(in_window)

    # Precio de referencia = primer cierre de cada ventana (causal: siempre pasado o presente)
    anchor_price = close.groupby(window_id_masked).transform("first")
    anchor_price = anchor_price.where(in_window)

    cum_return = (close - anchor_price) / anchor_price

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["in_window"] = in_window
    out["hour"] = hour
    out["anchor_price"] = anchor_price
    out["cum_return"] = cum_return
    return out


def generate_signals(df, ventana_horas, umbral_atr, hold_bars, atr_len):
    ind = indicators(df, ventana_horas, umbral_atr, hold_bars, atr_len)

    atr = ind["atr"]
    in_window = ind["in_window"]
    anchor_price = ind["anchor_price"]
    cum_return = ind["cum_return"]
    hour = ind["hour"]

    close = df["close"]

    threshold = umbral_atr * atr
    overshoot = (anchor_price - close) > threshold

    entries = (
        in_window
        & (cum_return < 0)
        & overshoot
        & atr.notna()
        & anchor_price.notna()
    ).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)

    # Índice de la última entrada vigente (causal: ffill solo usa el pasado)
    entry_idx_raw = np.where(entries.values, idx_arr, np.nan)
    entry_idx = pd.Series(entry_idx_raw, index=df.index).ffill()
    has_entry = entry_idx.notna()
    bars_since_entry = pd.Series(idx_arr, index=df.index) - entry_idx

    # Precio de referencia de la última entrada vigente
    entry_price_raw = np.where(entries.values, close.values, np.nan)
    entry_price = pd.Series(entry_price_raw, index=df.index).ffill()

    recovered = has_entry & (close >= entry_price)
    hold_exit = has_entry & (bars_since_entry >= hold_bars)
    forced_close = hour == 6

    exits = (recovered | hold_exit | forced_close).fillna(False)

    return entries, exits