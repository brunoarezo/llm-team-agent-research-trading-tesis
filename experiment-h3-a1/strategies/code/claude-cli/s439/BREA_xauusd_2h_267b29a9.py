import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (20, 150, "int"),
    "vol_ratio": (0.8, 2.5, "float"),
    "trail_n": (8, 60, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "max_hold": (20, 200, "int"),
}


def indicators(df, donchian_n, vol_ratio, trail_n, stop_atr, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de ruptura: máximo de las donchian_n barras ANTERIORES (excluye la actual)
    donchian_high = high.rolling(donchian_n, min_periods=donchian_n).max().shift(1)

    # Media móvil de volumen de tics (120 barras) y su ratio contra la barra actual
    vol_ma = volume.rolling(120, min_periods=1).mean()
    vol_ratio_series = volume / vol_ma.replace(0, np.nan)

    # Canal de arrastre para la salida: mínimo de las últimas trail_n barras (excluye la actual)
    trail_low = low.rolling(trail_n, min_periods=trail_n).min().shift(1)

    # ATR de 48 barras (true range clásico), sin usar información futura
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr48 = tr.rolling(48, min_periods=48).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "vol_ma_120": vol_ma,
            "vol_ratio": vol_ratio_series,
            "trail_low": trail_low,
            "atr_48": atr48,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, vol_ratio, trail_n, stop_atr, max_hold):
    ind = indicators(df, donchian_n, vol_ratio, trail_n, stop_atr, max_hold)

    close = df["close"].values
    donchian_high = ind["donchian_high"].values
    vratio = ind["vol_ratio"].values
    trail_low = ind["trail_low"].values
    atr48 = ind["atr_48"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            valid = (
                not math.isnan(donchian_high[i])
                and not math.isnan(vratio[i])
                and not math.isnan(atr48[i])
            )
            if valid and close[i] > donchian_high[i] and vratio[i] >= vol_ratio:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr48[i]
                bars_held = 0
        else:
            bars_held += 1
            do_exit = False

            # (1) canal de arrastre: cierre bajo el mínimo de las últimas trail_n barras
            if not math.isnan(trail_low[i]) and close[i] < trail_low[i]:
                do_exit = True

            # (2) stop por ATR calculado al momento de la entrada
            if not math.isnan(entry_atr):
                stop_level = entry_price - stop_atr * entry_atr
                if close[i] < stop_level:
                    do_exit = True

            # (3) tiempo máximo en la posición
            if bars_held >= max_hold:
                do_exit = True

            if do_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits