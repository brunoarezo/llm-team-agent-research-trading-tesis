import pandas as pd
import numpy as np

# Periodos de ATR fijados por la propia definicion de la idea (24h / 240h).
# No se declaran como parametros porque su papel es fijar la escala temporal
# del regimen de "corto plazo" vs "largo plazo"; lo que se calibra es el
# umbral de compresion, su persistencia, el ancho del canal de ruptura,
# el trailing y el filtro de volumen (los 5 parametros libres).
ATR_SHORT_PERIOD = 24
ATR_LONG_PERIOD = 240

PARAM_SPACE = {
    "comp_ratio": (0.2, 0.8, "float"),
    "comp_bars": (5, 50, "int"),
    "donchian_n": (10, 50, "int"),
    "trail_atr": (1.5, 5.0, "float"),
    "vol_mult": (0.6, 2.0, "float"),
}


def indicators(df, comp_ratio, comp_bars, donchian_n, trail_atr, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    comp_bars_int = int(comp_bars)
    donchian_n_int = int(donchian_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_short = tr.rolling(ATR_SHORT_PERIOD, min_periods=ATR_SHORT_PERIOD).mean()
    atr_long = tr.rolling(ATR_LONG_PERIOD, min_periods=ATR_LONG_PERIOD).mean()
    atr_ratio = atr_short / atr_long

    # Estado de compresion barra a barra (causal: solo usa datos hasta t).
    compressed = (atr_ratio < comp_ratio).astype(float)
    # Persistencia: True solo si las ultimas comp_bars barras (incluida la
    # actual) estuvieron TODAS comprimidas.
    compressed_streak = (
        compressed.rolling(comp_bars_int, min_periods=comp_bars_int).sum()
        >= comp_bars_int
    ).astype(float)

    # Canal de Donchian con las N barras PREVIAS (excluye la barra actual)
    # para que la ruptura se compare contra un techo ya conocido, evitando
    # que la propia barra de ruptura contamine su propio umbral.
    donchian_high = high.rolling(donchian_n_int, min_periods=donchian_n_int).max().shift(1)

    # Media de volumen de las 24 barras PREVIAS (excluye la barra actual) para
    # que el pico de volumen de la ruptura no se diluya en su propio promedio.
    vol_ma = volume.rolling(ATR_SHORT_PERIOD, min_periods=ATR_SHORT_PERIOD).mean().shift(1)
    vol_ratio = volume / vol_ma

    # Minimo de las comp_bars barras previas a cada punto (referencia de stop
    # inicial), tambien excluyendo la barra actual.
    prior_low_min = low.rolling(comp_bars_int, min_periods=1).min().shift(1)

    out = pd.DataFrame(
        {
            "atr_short": atr_short,
            "atr_long": atr_long,
            "atr_ratio": atr_ratio,
            "compressed_streak": compressed_streak,
            "donchian_high": donchian_high,
            "vol_ratio": vol_ratio,
            "prior_low_min": prior_low_min,
        },
        index=df.index,
    )
    return out


def generate_signals(df, comp_ratio, comp_bars, donchian_n, trail_atr, vol_mult):
    ind = indicators(df, comp_ratio, comp_bars, donchian_n, trail_atr, vol_mult)
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # La compresion exigida es la del CIERRE DE LA BARRA ANTERIOR: la barra
    # de ruptura expande el ATR por definicion, asi que exigir la compresion
    # en la propia barra de ruptura la hace imposible (contradiccion que
    # bloqueaba toda entrada). Se exige que la barra previa cerrara ya en
    # regimen comprimido, y la ruptura ocurre en la barra actual.
    compressed_ok = ind["compressed_streak"].shift(1).fillna(0.0) >= 1.0
    breakout = close > ind["donchian_high"]
    vol_ok = ind["vol_ratio"] > vol_mult

    entries = (compressed_ok & breakout & vol_ok).fillna(False).astype(bool)

    n = len(df)
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    atr_short_arr = ind["atr_short"].to_numpy()
    atr_ratio_arr = ind["atr_ratio"].to_numpy()
    prior_low_min_arr = ind["prior_low_min"].to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    highest_since_entry = np.nan
    initial_stop = np.nan

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                highest_since_entry = high_arr[i]
                floor = prior_low_min_arr[i]
                initial_stop = floor if not np.isnan(floor) else low_arr[i]
        else:
            if high_arr[i] > highest_since_entry:
                highest_since_entry = high_arr[i]

            atr_s = atr_short_arr[i]
            if np.isnan(atr_s):
                chandelier_stop = -np.inf
            else:
                chandelier_stop = highest_since_entry - trail_atr * atr_s

            stop_level = chandelier_stop
            if not np.isnan(initial_stop) and initial_stop > stop_level:
                stop_level = initial_stop

            ratio = atr_ratio_arr[i]
            regime_exhausted = (not np.isnan(ratio)) and (ratio < comp_ratio)

            if close_arr[i] < stop_level or regime_exhausted:
                exits_arr[i] = True
                in_position = False
                highest_since_entry = np.nan
                initial_stop = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits