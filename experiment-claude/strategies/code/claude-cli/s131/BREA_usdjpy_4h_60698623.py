import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (5, 40, "int"),
    "exit_n": (3, 20, "int"),
    "atr_len": (5, 40, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, entry_n, exit_n, atr_len, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian para la entrada: máximo de las entry_n barras
    # anteriores, excluyendo la barra actual (shift(1) tras el rolling).
    donchian_high = high.rolling(entry_n).max().shift(1)

    # Canal de Donchian para la salida: mínimo de las exit_n barras
    # anteriores, excluyendo la barra actual.
    donchian_low = low.rolling(exit_n).min().shift(1)

    # ATR causal de atr_len barras (rango verdadero con cierre previo).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low": donchian_low,
            "atr": atr,
            "tr": tr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_n, exit_n, atr_len, atr_mult):
    ind = indicators(df, entry_n, exit_n, atr_len, atr_mult)
    close = df["close"]
    donchian_high = ind["donchian_high"]
    donchian_low = ind["donchian_low"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    dh_vals = donchian_high.to_numpy()
    dl_vals = donchian_low.to_numpy()
    atr_vals = atr.to_numpy()

    in_position = False
    highest_close_since_entry = -np.inf

    for i in range(n):
        c = close_vals[i]

        if not in_position:
            dh = dh_vals[i]
            if not np.isnan(dh) and not np.isnan(c) and c > dh:
                entries[i] = True
                in_position = True
                highest_close_since_entry = c
            continue

        # En posición: actualizar el máximo de cierre alcanzado desde la
        # entrada y evaluar las dos condiciones de salida.
        if not np.isnan(c):
            if c > highest_close_since_entry:
                highest_close_since_entry = c

        dl = dl_vals[i]
        a = atr_vals[i]

        exit_channel = (not np.isnan(dl)) and (not np.isnan(c)) and (c < dl)
        exit_atr = (
            (not np.isnan(a))
            and (not np.isnan(c))
            and (c < highest_close_since_entry - atr_mult * a)
        )

        if exit_channel or exit_atr:
            exits[i] = True
            in_position = False
            highest_close_since_entry = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits