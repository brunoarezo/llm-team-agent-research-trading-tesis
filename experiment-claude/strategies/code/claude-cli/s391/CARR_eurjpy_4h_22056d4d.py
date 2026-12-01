import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (50, 350, "int"),
    "slope_bars": (10, 80, "int"),
    "retro_bars": (5, 40, "int"),
    "retro_atr": (0.5, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_largo, slope_bars, retro_bars, retro_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_largo).mean()
    ma_prev = ma.shift(slope_bars)
    slope = ma - ma_prev

    prev_high_max = high.rolling(retro_bars).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ma_largo).mean()

    retro_norm = (prev_high_max - close) / atr

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_slope"] = slope
    out["prev_high_max"] = prev_high_max
    out["atr"] = atr
    out["retro_norm"] = retro_norm
    return out


def generate_signals(df, ma_largo, slope_bars, retro_bars, retro_atr, hold_max):
    ind = indicators(df, ma_largo, slope_bars, retro_bars, retro_atr, hold_max)
    close = df["close"]

    pendiente_positiva = ind["ma_slope"] > 0
    retroceso_suficiente = ind["retro_norm"] > retro_atr
    reanudacion = close > close.shift(1)

    valid = ind["ma"].notna() & ind["prev_high_max"].notna() & ind["atr"].notna() & (ind["atr"] > 0)

    entries = pendiente_positiva & retroceso_suficiente & reanudacion & valid
    entries = entries.fillna(False)

    recupero_maximo = close > ind["prev_high_max"].shift(1)
    ruptura_estructural = close < ind["ma"]

    exits_signal = (recupero_maximo | ruptura_estructural).fillna(False)

    # Conteo de barras desde la última entrada para aplicar hold_max
    entries_idx = np.where(entries.to_numpy())[0]
    n = len(df)
    exits = exits_signal.to_numpy().copy()

    bars_since_entry = np.full(n, -1, dtype=np.int64)
    last_entry = -1
    for i in range(n):
        if entries.iat[i]:
            last_entry = i
        if last_entry >= 0:
            bars_since_entry[i] = i - last_entry

    hold_exit = bars_since_entry >= hold_max
    exits = exits | hold_exit

    exits = pd.Series(exits, index=df.index)

    return entries, exits