import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "k_exp": (1.3, 2.8, "float"),
    "ma_largo": (50, 220, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, atr_n, k_exp, ma_largo, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    rango_medio = rango.rolling(atr_n).mean()

    ma_larga = close.rolling(ma_largo).mean()

    rango_seguro = rango.replace(0, np.nan)
    posicion_en_rango = (close - low) / rango_seguro

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["ratio_expansion"] = rango / rango_medio
    out["ma_larga"] = ma_larga
    out["posicion_en_rango"] = posicion_en_rango
    out["expansion_bajista"] = close < open_
    return out


def generate_signals(df, atr_n, k_exp, ma_largo, hold_bars):
    ind = indicators(df, atr_n, k_exp, ma_largo, hold_bars)

    close = df["close"]

    expansion_fuerte = ind["ratio_expansion"] > k_exp
    vela_bajista = ind["expansion_bajista"]
    estructura_larga_intacta = close > ind["ma_larga"]
    cierre_tercio_inferior = ind["posicion_en_rango"] <= (1.0 / 3.0)

    entries = (
        expansion_fuerte
        & vela_bajista
        & estructura_larga_intacta
        & cierre_tercio_inferior
    ).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    high_arr = df["high"].to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    for i in range(n):
        if in_position:
            barras_transcurridas = i - entry_idx
            if close_arr[i] > entry_high or barras_transcurridas >= hold_bars:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_high = high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits