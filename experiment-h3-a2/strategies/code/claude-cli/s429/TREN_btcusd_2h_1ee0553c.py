import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla_len": (120, 600, "int"),
    "media_len": (40, 130, "int"),
    "rapida_len": (8, 36, "int"),
    "trail_atr": (2.5, 6.0, "float"),
}


def indicators(df, ancla_len, media_len, rapida_len, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_ancla = close.rolling(ancla_len).mean()
    sma_media = close.rolling(media_len).mean()
    sma_rapida = close.rolling(rapida_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr48 = tr.rolling(48).mean()

    cross_up = (sma_rapida > sma_media) & (sma_rapida.shift(1) <= sma_media.shift(1))
    cross_down = (sma_rapida < sma_media) & (sma_rapida.shift(1) >= sma_media.shift(1))

    out = pd.DataFrame(
        {
            "sma_ancla": sma_ancla,
            "sma_media": sma_media,
            "sma_rapida": sma_rapida,
            "atr48": atr48,
            "cross_up": cross_up,
            "cross_down": cross_down,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ancla_len, media_len, rapida_len, trail_atr):
    close = df["close"]
    ind = indicators(df, ancla_len, media_len, rapida_len, trail_atr)

    sma_ancla = ind["sma_ancla"]
    sma_rapida = ind["sma_rapida"]
    atr48 = ind["atr48"]
    cross_up = ind["cross_up"]
    cross_down = ind["cross_down"]

    valid = sma_ancla.notna() & sma_rapida.notna() & atr48.notna()

    trend_up = (close > sma_ancla) & (sma_rapida > sma_ancla)
    entry_signal = valid & trend_up & cross_up

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    sma_ancla_vals = sma_ancla.to_numpy()
    atr_vals = atr48.to_numpy()
    cross_down_vals = cross_down.to_numpy()
    entry_signal_vals = entry_signal.to_numpy()

    in_position = False
    highest_close = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries[i] = True
                in_position = True
                highest_close = close_vals[i]
            continue

        # en posicion: actualizar el pico para el trailing stop
        if close_vals[i] > highest_close:
            highest_close = close_vals[i]

        exit_cross = bool(cross_down_vals[i])
        exit_break_ancla = (
            not np.isnan(sma_ancla_vals[i]) and close_vals[i] < sma_ancla_vals[i]
        )
        trail_stop_level = (
            highest_close - trail_atr * atr_vals[i]
            if not np.isnan(atr_vals[i])
            else np.nan
        )
        exit_trail = (
            not np.isnan(trail_stop_level) and close_vals[i] < trail_stop_level
        )

        if exit_cross or exit_break_ancla or exit_trail:
            exits[i] = True
            in_position = False
            highest_close = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits