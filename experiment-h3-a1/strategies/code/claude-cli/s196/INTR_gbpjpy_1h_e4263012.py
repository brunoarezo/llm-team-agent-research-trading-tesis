import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_mecha": (0.2, 0.7, "float"),   # mecha inferior como fracción mínima del rango de la barra
    "k_rango": (1.0, 2.2, "float"),   # expansión del rango de la barra vs su media reciente
    "k_tics": (1.0, 2.2, "float"),    # expansión del volumen de tics vs su media reciente
    "n": (5, 30, "int"),              # ventana para las medias de referencia (rango y volumen)
    "hold_max": (4, 20, "int"),       # barras 1h máximas en la posición antes de salir por tiempo
}


def indicators(df, k_mecha, k_rango, k_tics, n, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    mecha_inferior = np.minimum(open_, close) - low

    # Medias de referencia calculadas SOLO con barras previas a la actual (shift(1))
    # para no contaminar el promedio con el propio pico que se está evaluando.
    media_rango = rango.shift(1).rolling(n, min_periods=n).mean()
    media_volumen = volume.shift(1).rolling(n, min_periods=n).mean()

    # rango puede ser 0 en dojis perfectos; se evita división por cero para el ratio informativo
    rango_seguro = rango.replace(0, np.nan)
    ratio_mecha = mecha_inferior / rango_seguro
    ratio_rango = rango / media_rango
    ratio_volumen = volume / media_volumen

    cond_mecha = mecha_inferior > (k_mecha * rango)
    cond_rango = rango > (k_rango * media_rango)
    cond_volumen = volume > (k_tics * media_volumen)

    raw_signal = cond_mecha & cond_rango & cond_volumen

    out = pd.DataFrame(
        {
            "rango": rango,
            "mecha_inferior": mecha_inferior,
            "ratio_mecha": ratio_mecha,
            "media_rango": media_rango,
            "ratio_rango": ratio_rango,
            "media_volumen": media_volumen,
            "ratio_volumen": ratio_volumen,
            "raw_signal": raw_signal.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_mecha, k_rango, k_tics, n, hold_max):
    ind = indicators(df, k_mecha, k_rango, k_tics, n, hold_max)
    raw = ind["raw_signal"].to_numpy() > 0.5

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            if (close[i] > entry_high) or (close[i] < entry_low) or (bars_held >= hold_max):
                exits[i] = True
                in_position = False
        elif raw[i]:
            entries[i] = True
            in_position = True
            entry_high = high[i]
            entry_low = low[i]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits