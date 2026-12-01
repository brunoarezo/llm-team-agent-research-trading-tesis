import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_mult": (1.5, 5.0, "float"),      # v: múltiplo de la mediana de volumen para considerar pico anómalo
    "ret_atr_mult": (0.5, 3.0, "float"),  # r: múltiplo del ATR para el retorno mínimo de caída de la barra
    "atr_period": (50, 150, "int"),       # ventana del ATR (barras de 30min)
    "vol_lookback": (100, 300, "int"),    # ventana para la mediana de volumen
    "max_hold_bars": (3, 20, "int"),      # h: número máximo de barras en la posición
}


def indicators(df, vol_mult, ret_atr_mult, atr_period, vol_lookback, max_hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]
    prev_close = close.shift(1)

    # True range / ATR causal (solo usa datos hasta la barra actual)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Mediana de volumen causal
    median_volume = volume.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    rel_volume = volume / median_volume

    # Retorno de la barra en unidades de precio (open -> close)
    bar_move = close - open_

    # Posición del cierre dentro del rango de la barra (0 = mínimo, 1 = máximo)
    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    mid_range = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "atr": atr,
            "median_volume": median_volume,
            "rel_volume": rel_volume,
            "bar_move": bar_move,
            "close_pos": close_pos,
            "mid_range": mid_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_mult, ret_atr_mult, atr_period, vol_lookback, max_hold_bars):
    ind = indicators(
        df,
        vol_mult=vol_mult,
        ret_atr_mult=ret_atr_mult,
        atr_period=atr_period,
        vol_lookback=vol_lookback,
        max_hold_bars=max_hold_bars,
    )

    low = df["low"]
    close = df["close"]

    atr = ind["atr"]
    rel_volume = ind["rel_volume"]
    bar_move = ind["bar_move"]
    close_pos = ind["close_pos"]
    mid_range = ind["mid_range"]

    # --- Condiciones de la barra señal (bar t) ---
    cond_volume = rel_volume > vol_mult
    cond_return = bar_move < (-ret_atr_mult * atr)
    cond_close_low_third = close_pos <= (1.0 / 3.0)

    raw_signal = cond_volume & cond_return & cond_close_low_third
    raw_signal = raw_signal.fillna(False)

    # Entrada en la apertura de la barra siguiente a la señal
    entries = raw_signal.shift(1, fill_value=False)
    entries = entries.fillna(False).astype(bool)

    # --- Contexto de la barra señal, alineado a la barra de entrada (t+1) ---
    signal_mid_at_next = mid_range.shift(1)
    signal_low_at_next = low.shift(1)
    signal_atr_at_next = atr.shift(1)

    active_mid = signal_mid_at_next.where(entries).ffill()
    active_low = signal_low_at_next.where(entries).ffill()
    active_atr = signal_atr_at_next.where(entries).ffill()

    # Número de barras desde la última entrada (0 en la propia barra de entrada)
    idx_arr = pd.Series(np.arange(len(df)), index=df.index, dtype="float64")
    last_entry_idx = idx_arr.where(entries).ffill()
    bars_since_entry = idx_arr - last_entry_idx

    has_active_trade = active_mid.notna() & bars_since_entry.notna()
    bars_since_entry = bars_since_entry.fillna(-1)

    # --- Condiciones de salida ---
    take_profit = close >= active_mid
    stop_loss = close < (active_low - 0.5 * active_atr)
    time_exit = bars_since_entry >= max_hold_bars

    exits_raw = (take_profit | stop_loss | time_exit) & has_active_trade
    # Evitar salir en la misma barra de entrada
    exits_raw = exits_raw & (bars_since_entry >= 1)

    exits = exits_raw.fillna(False).astype(bool)
    entries = entries.fillna(False).astype(bool)

    return entries, exits