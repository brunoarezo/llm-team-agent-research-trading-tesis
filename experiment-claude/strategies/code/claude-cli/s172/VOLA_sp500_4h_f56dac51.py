import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.0, 4.0, "float"),
    "exit_n": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, atr_n, range_mult, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con barras PREVIAS (excluye la barra actual) para que la
    # barra de pánico no infle su propio umbral de comparación.
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    range_bar = high - low
    expansion = range_bar / atr

    # Posicion del cierre dentro del rango de la barra (0 = low, 1 = high)
    close_pos = (close - low) / range_bar.replace(0.0, np.nan)

    # Resistencia = maximo de los `exit_n` bars anteriores a la barra actual
    # (excluye la barra actual). Cuando se abre una entrada en la barra i,
    # este valor tomado en i representa el maximo de las exit_n barras
    # anteriores a la entrada, tal como pide la regla de salida.
    resistance = high.rolling(exit_n, min_periods=exit_n).max().shift(1)

    entry_condition = (expansion > range_mult) & (close_pos < 0.25) & (close < open_)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "range_bar": range_bar,
            "expansion": expansion,
            "close_pos": close_pos,
            "resistance_exit_n": resistance,
            "entry_condition": entry_condition.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, range_mult, exit_n, hold_max):
    ind = indicators(df, atr_n, range_mult, exit_n, hold_max)

    close = df["close"].to_numpy()
    cond = ind["entry_condition"].fillna(0.0).to_numpy().astype(bool)
    resistance = ind["resistance_exit_n"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    exit_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            level_hit = (not np.isnan(exit_level)) and (close[i] > exit_level)
            if level_hit or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_i = -1
                exit_level = np.nan
            continue

        # Solo se puede entrar si la barra anterior (ya cerrada) disparo la
        # condicion; la entrada se ejecuta en la apertura de la barra actual.
        if i > 0 and cond[i - 1]:
            entries[i] = True
            in_position = True
            entry_i = i
            exit_level = resistance[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits