import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "salida_n": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
    "umbral_atr": (0.5, 1.3, "float"),
}


def indicators(df, donchian_n, atr_n, salida_n, hold_max, umbral_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de ruptura: máximo de los `donchian_n` cierres PREVIOS (excluye la barra actual)
    donchian_high = close.shift(1).rolling(donchian_n).max()

    # Mínimo de salida: mínimo de los `salida_n` cierres PREVIOS
    salida_low = close.shift(1).rolling(salida_n).min()

    # ATR clásico (True Range con cierre previo, sin adelantar información)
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

    # ATR normalizado por precio, y su mediana móvil (ventana = atr_n * 5)
    atr_norm = atr / close
    atr_median = atr_norm.rolling(atr_n * 5).median()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "salida_low": salida_low,
            "atr": atr,
            "atr_norm": atr_norm,
            "atr_median": atr_median,
            "atr_umbral": umbral_atr * atr_median,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, atr_n, salida_n, hold_max, umbral_atr):
    ind = indicators(df, donchian_n, atr_n, salida_n, hold_max, umbral_atr)

    close = df["close"]

    breakout = close > ind["donchian_high"]
    rango_contenido = ind["atr_norm"] < ind["atr_umbral"]
    entry_signal = (breakout & rango_contenido).fillna(False).to_numpy()

    salida_low = ind["salida_low"].to_numpy()
    close_vals = close.to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = (not np.isnan(salida_low[i])) and (close_vals[i] < salida_low[i])
            hit_time = bars_in_trade >= hold_max
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_signal[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits