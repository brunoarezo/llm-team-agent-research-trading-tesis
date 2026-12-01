import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_rank": (60, 400, "int"),
    "pct_comp": (0.1, 0.5, "float"),
    "n_salida": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, n_canal, n_rank, pct_comp, n_salida, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n_canal_i = int(n_canal)
    n_rank_i = int(n_rank)
    n_salida_i = int(n_salida)

    canal_max = high.rolling(n_canal_i).max()
    canal_min = low.rolling(n_canal_i).min()
    ancho = (canal_max - canal_min) / close

    rank_pct = ancho.rolling(n_rank_i).apply(
        lambda x: (x[:-1] < x[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=True,
    )

    ruptura_nivel = close.shift(1).rolling(n_canal_i).max()
    salida_nivel = low.shift(1).rolling(n_salida_i).min()

    out = pd.DataFrame(index=df.index)
    out["ancho_canal"] = ancho
    out["rank_ancho"] = rank_pct
    out["ruptura_nivel"] = ruptura_nivel
    out["salida_nivel"] = salida_nivel
    out["comprimido"] = rank_pct < pct_comp
    return out


def generate_signals(df, n_canal, n_rank, pct_comp, n_salida, hold_max):
    ind = indicators(df, n_canal, n_rank, pct_comp, n_salida, hold_max)
    close = df["close"]

    comprimido = ind["comprimido"].fillna(False)
    ruptura = close > ind["ruptura_nivel"]

    entries = (comprimido & ruptura).fillna(False)

    salida_precio = (close < ind["salida_nivel"]).fillna(False)

    hold_max_i = int(hold_max)
    n = len(df)
    entries_arr = entries.to_numpy()
    salida_arr = salida_precio.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if salida_arr[i] or bars_in_pos >= hold_max_i:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits