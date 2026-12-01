import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "comp_n": (5, 30, "int"),
    "comp_mult": (0.5, 1.5, "float"),
    "exit_n": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, don_n, comp_n, comp_mult, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero (true range) usando solo datos de la barra actual y el
    # cierre previo, sin ninguna anticipación temporal.
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR de referencia de largo plazo (100 barras cerradas, incluyendo la actual
    # ya que en el momento de evaluar la barra ya está cerrada).
    atr100 = tr.rolling(100, min_periods=100).mean()

    # Rango verdadero medio de compresión reciente (comp_n barras cerradas).
    avg_tr_comp = tr.rolling(comp_n, min_periods=comp_n).mean()

    # Canal de Donchian de ruptura (máximo de don_n barras), desplazado una
    # barra para que el cierre actual se compare contra el canal formado
    # ANTES de la barra en curso (evita la trivialidad de comparar close
    # contra un máximo que incluye su propio high).
    donchian_high = high.rolling(don_n, min_periods=don_n).max().shift(1)

    # Canal corto opuesto para la salida (mínimo de exit_n barras), también
    # desplazado una barra por la misma razón.
    donchian_low_exit = low.rolling(exit_n, min_periods=exit_n).min().shift(1)

    # Umbral de compresión: comp_mult veces el ATR de 100 barras.
    compression_threshold = comp_mult * atr100

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr100": atr100,
            "avg_tr_comp": avg_tr_comp,
            "compression_threshold": compression_threshold,
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, comp_n, comp_mult, exit_n, hold_max):
    ind = indicators(df, don_n, comp_n, comp_mult, exit_n, hold_max)
    close = df["close"]

    # Condición de ruptura confirmada al cierre + compresión previa.
    raw_entry = (close > ind["donchian_high"]) & (
        ind["avg_tr_comp"] < ind["compression_threshold"]
    )
    raw_entry = raw_entry.fillna(False).to_numpy()

    # Pérdida del canal corto opuesto (trailing natural de salida).
    exit_channel = (close < ind["donchian_low_exit"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_channel[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s