import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "mom_n": (5, 40, "int"),
    "vol_n": (10, 60, "int"),
    "atr_mult": (1.0, 5.0, "float"),
}


def indicators(df, ma_n, mom_n, vol_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Media móvil de tendencia
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # Momentum: retorno acumulado de las últimas mom_n barras
    momentum = close.pct_change(periods=mom_n)

    # Filtro de participación: volumen de tics reciente vs volumen de tics de fondo
    vol_fast = volume.rolling(window=5, min_periods=5).mean()
    vol_slow = volume.rolling(window=vol_n, min_periods=vol_n).mean()

    # ATR de 14 barras (causal: usa solo cierre previo y barra actual)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    # Condición de entrada base (sin el stop, que depende del precio de entrada)
    raw_entry = (close > sma) & (momentum > 0) & (vol_fast > vol_slow)
    raw_entry = raw_entry.fillna(False)

    # Precio de entrada vigente: se fija en cada barra de entrada y se arrastra
    # hacia adelante (causal, no usa información futura) hasta la siguiente entrada.
    entry_price = close.where(raw_entry).ffill()
    stop_level = entry_price - atr_mult * atr

    out = pd.DataFrame(
        {
            "sma": sma,
            "momentum": momentum,
            "vol_fast": vol_fast,
            "vol_slow": vol_slow,
            "atr": atr,
            "entry_price": entry_price,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, mom_n, vol_n, atr_mult):
    ind = indicators(df, ma_n, mom_n, vol_n, atr_mult)
    close = df["close"]

    entries = (
        (close > ind["sma"])
        & (ind["momentum"] > 0)
        & (ind["vol_fast"] > ind["vol_slow"])
    )
    entries = entries.fillna(False)

    exit_ma = close < ind["sma"]
    exit_stop = close < ind["stop_level"]
    exits = (exit_ma | exit_stop).fillna(False)

    return entries.astype(bool), exits.astype(bool)