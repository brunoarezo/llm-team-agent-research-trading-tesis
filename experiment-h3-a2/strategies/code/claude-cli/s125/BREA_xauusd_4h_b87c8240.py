import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (20, 100, "int"),
    "n_exit": (10, 50, "int"),
    "ma_filter": (30, 150, "int"),
    "atr_stop": (1.5, 6.0, "float"),
    "atr_period": (7, 28, "int"),
}


def indicators(df, n_entry, n_exit, ma_filter, atr_stop, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian superior para la entrada (excluye la barra actual)
    donchian_high = high.shift(1).rolling(window=n_entry, min_periods=n_entry).max()

    # Canal de Donchian inferior para la salida por trailing (excluye la barra actual)
    donchian_low = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    # Filtro de dirección estructural
    ma = close.rolling(window=ma_filter, min_periods=ma_filter).mean()

    # ATR de atr_period barras (Wilder simplificado con media móvil simple)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["ma_filter"] = ma
    out["atr"] = atr
    return out


def generate_signals(df, n_entry, n_exit, ma_filter, atr_stop, atr_period):
    close = df["close"]
    ind = indicators(df, n_entry, n_exit, ma_filter, atr_stop, atr_period)

    donchian_high = ind["donchian_high"]
    donchian_low = ind["donchian_low"]
    ma = ind["ma_filter"]
    atr = ind["atr"]

    raw_entry = (close > donchian_high) & (close > ma)
    raw_exit_channel = close < donchian_low

    valid = raw_entry.notna() & raw_exit_channel.notna() & atr.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_atr = 0.0
    peak_close = -np.inf

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    raw_exit_channel_vals = raw_exit_channel.values
    atr_vals = atr.values
    valid_vals = valid.values

    for i in range(len(df)):
        if not valid_vals[i]:
            continue

        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                entry_atr = atr_vals[i]
                peak_close = close_vals[i]
                entries.iloc[i] = True
        else:
            # Actualizar el máximo de cierre alcanzado en la operación
            if close_vals[i] > peak_close:
                peak_close = close_vals[i]

            hit_channel = raw_exit_channel_vals[i]
            hit_atr_stop = (peak_close - close_vals[i]) > (atr_stop * entry_atr)

            if hit_channel or hit_atr_stop:
                exits.iloc[i] = True
                in_position = False
                entry_atr = 0.0
                peak_close = -np.inf

    return entries, exits