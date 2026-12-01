import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (20, 80, "int"),
    "atr_n": (7, 28, "int"),
    "mult_vol": (1.0, 2.5, "float"),
    "vol_ma_n": (20, 80, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, don_n, atr_n, mult_vol, vol_ma_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de ruptura: máximo de las don_n barras anteriores (excluye la actual)
    donchian_high = high.rolling(don_n).max().shift(1)

    # Canal de salida más corto: mínimo de las don_n/2 barras anteriores (excluye la actual)
    exit_n = max(int(don_n // 2), 1)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)

    # Media móvil de volumen (tics) de vol_ma_n barras, usando solo datos pasados y actuales
    vol_ma = volume.rolling(vol_ma_n).mean()

    # ATR(atr_n) clásico con true range
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # ATR de hace don_n barras, para el régimen de expansión
    atr_lag = atr.shift(don_n)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["volume"] = volume
    out["vol_ma"] = vol_ma
    out["vol_threshold"] = mult_vol * vol_ma
    out["atr"] = atr
    out["atr_lag"] = atr_lag
    out["atr_expansion"] = atr - atr_lag

    return out


def generate_signals(df, don_n, atr_n, mult_vol, vol_ma_n, stop_atr):
    ind = indicators(df, don_n, atr_n, mult_vol, vol_ma_n, stop_atr)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    vol_confirm = ind["volume"] > ind["vol_threshold"]
    expansion_regime = ind["atr"] > ind["atr_lag"]

    entries = breakout & vol_confirm & expansion_regime
    entries = entries.fillna(False)

    # Salida por canal corto
    exit_channel = close < ind["donchian_low_exit"]

    # Salida por stop en ATR desde el precio de entrada:
    # se recalcula el precio de entrada como el close en la barra de cada señal de entrada,
    # propagado hacia adelante hasta la siguiente entrada (sin usar información futura).
    entry_price = close.where(entries).ffill()
    stop_level = entry_price - stop_atr * ind["atr"]
    exit_stop = close < stop_level

    exits = (exit_channel | exit_stop).fillna(False)

    return entries, exits