import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (50, 200, "int"),
    "ma_corto": (5, 30, "int"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, ma_largo, ma_corto, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ma_largo_line = close.rolling(window=ma_largo, min_periods=ma_largo).mean()
    ma_corto_line = close.rolling(window=ma_corto, min_periods=ma_corto).mean()

    # distancia de la barra a la estructura de carry (continua)
    carry_dist = close - ma_largo_line
    # profundidad del retroceso intrabarra (continua)
    pullback_range = open_ - close

    out = pd.DataFrame(
        {
            "ma_largo": ma_largo_line,
            "ma_corto": ma_corto_line,
            "carry_dist": carry_dist,
            "pullback_range": pullback_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_largo, ma_corto, hold_bars):
    ind = indicators(df, ma_largo, ma_corto, hold_bars)
    ma_largo_line = ind["ma_largo"]
    ma_corto_line = ind["ma_corto"]

    close = df["close"]
    open_ = df["open"]

    # condiciones sobre la barra t (cerrada): estructura de carry intacta,
    # retroceso en la barra y retroceso poco profundo dentro de la estructura
    structure_up = (close > ma_largo_line).to_numpy(dtype=bool)
    pullback_bar = (close < open_).to_numpy(dtype=bool)
    shallow_pullback = (close < ma_corto_line).to_numpy(dtype=bool)

    raw_signal = structure_up & pullback_bar & shallow_pullback

    # estructura de carry rota en la barra t
    structure_broken = (close < ma_largo_line).to_numpy(dtype=bool)

    n = len(df)

    # la señal de la barra t se ejecuta en la apertura de t+1 -> desplazamos
    # un paso hacia adelante en el tiempo (sin usar información futura: el
    # valor desplazado en la posición i proviene únicamente de la barra i-1)
    signal_entry_trigger = np.zeros(n, dtype=bool)
    signal_entry_trigger[1:] = raw_signal[:-1]

    structure_exit_trigger = np.zeros(n, dtype=bool)
    structure_exit_trigger[1:] = structure_broken[:-1]

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if structure_exit_trigger[i] or bars_in_trade >= hold_bars:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

        if (not in_position) and signal_entry_trigger[i]:
            entries_out[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index).astype(bool)
    exits = pd.Series(exits_out, index=df.index).astype(bool)

    return entries, exits