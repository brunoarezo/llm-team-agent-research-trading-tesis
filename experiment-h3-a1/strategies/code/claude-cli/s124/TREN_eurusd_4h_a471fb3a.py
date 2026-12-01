import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (20, 80, "int"),
    "trail_n": (5, 30, "int"),
    "ma_filtro": (50, 250, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, canal_n, trail_n, ma_filtro, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian de entrada: máximo de canal_n barras previas (excluye la actual)
    donchian_high = high.rolling(canal_n).max().shift(1)

    # Trailing de salida: mínimo de trail_n barras previas (excluye la actual)
    trail_low = low.rolling(trail_n).min().shift(1)

    # Media móvil larga y su valor desplazado para medir pendiente
    ma = close.rolling(ma_filtro).mean()
    slope_lag = max(int(ma_filtro / 2), 1)
    ma_prev = ma.shift(slope_lag)

    # ATR de 14 barras (True Range clásico, sin usar la barra futura)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["trail_low"] = trail_low
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["atr"] = atr
    return out


def generate_signals(df, canal_n, trail_n, ma_filtro, stop_atr):
    ind = indicators(df, canal_n, trail_n, ma_filtro, stop_atr)

    close = df["close"].values
    high = df["high"].values
    donchian_high = ind["donchian_high"].values
    trail_low = ind["trail_low"].values
    ma = ind["ma"].values
    ma_prev = ind["ma_prev"].values
    atr = ind["atr"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    max_price_since_entry = -np.inf

    for i in range(n):
        c = close[i]
        if in_position:
            if high[i] > max_price_since_entry:
                max_price_since_entry = high[i]

            atr_i = atr[i]
            hard_stop = (not np.isnan(atr_i)) and (
                c <= max_price_since_entry - stop_atr * atr_i
            )
            trail_stop = (not np.isnan(trail_low[i])) and (c < trail_low[i])

            if hard_stop or trail_stop:
                exits[i] = True
                in_position = False
                max_price_since_entry = -np.inf
        else:
            valid = (
                not np.isnan(donchian_high[i])
                and not np.isnan(ma[i])
                and not np.isnan(ma_prev[i])
            )
            if valid and (c > donchian_high[i]) and (ma[i] > ma_prev[i]):
                entries[i] = True
                in_position = True
                max_price_since_entry = high[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits