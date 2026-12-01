import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_period": (40, 160, "int"),
    "vol_lookback": (40, 160, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "close_position": (0.65, 0.95, "float"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, ma_period, vol_lookback, vol_mult, close_position, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Mediana del volumen de tics sobre las N barras PREVIAS (excluye la barra actual)
    vol_median_prev = volume.shift(1).rolling(vol_lookback, min_periods=vol_lookback).median()
    vol_ratio = volume / vol_median_prev.replace(0, np.nan)

    # Posicion del cierre dentro del rango high-low de la barra
    bar_range = (high - low).replace(0, np.nan)
    range_pos = (close - low) / bar_range

    # Filtro de tendencia
    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    # ATR de 50 barras (fijo), calculado sin usar informacion futura
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(50, min_periods=50).mean()

    cond_vol = vol_ratio > vol_mult
    cond_close_pos = range_pos >= close_position
    cond_trend = close > ma

    raw_signal = (cond_vol & cond_close_pos & cond_trend).astype(float)

    out = pd.DataFrame(
        {
            "vol_ratio": vol_ratio,
            "range_pos": range_pos,
            "ma": ma,
            "atr50": atr50,
            "raw_signal": raw_signal,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_period, vol_lookback, vol_mult, close_position, hold_bars):
    ind = indicators(df, ma_period, vol_lookback, vol_mult, close_position, hold_bars)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr50 = ind["atr50"].to_numpy()

    # La condicion se evalua al cierre de la barra t; la entrada real ocurre
    # en la barra siguiente (t+1), que es cuando se conoce raw_signal[t].
    raw_signal = ind["raw_signal"].fillna(0.0).to_numpy()
    entry_trigger = np.zeros(len(df), dtype=bool)
    entry_trigger[1:] = raw_signal[:-1] > 0.5  # shift(1), sin mirar al futuro

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    atr_mult = 2.0  # objetivo fijo de 2 ATR(50)

    in_position = False
    bars_held = 0
    entry_price = np.nan
    entry_atr = np.nan
    signal_low = np.nan  # minimo de la barra de senal (t = entrada - 1)

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close[i]

            stop_hit = (not math.isnan(signal_low)) and (c < signal_low)
            target_hit = (
                (not math.isnan(entry_atr))
                and (c >= entry_price + atr_mult * entry_atr)
            )
            time_hit = bars_held >= hold_bars

            if stop_hit or target_hit or time_hit:
                exits[i] = True
                in_position = False

        if not in_position:
            if entry_trigger[i] and i >= 1:
                entries[i] = True
                in_position = True
                bars_held = 0
                entry_price = close[i]
                entry_atr = atr50[i]
                signal_low = low[i - 1]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s