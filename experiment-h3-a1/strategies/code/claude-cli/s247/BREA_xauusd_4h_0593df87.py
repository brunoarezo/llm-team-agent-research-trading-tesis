import pandas as pd

PARAM_SPACE = {
    "don_n": (10, 80, "int"),
    "atr_n": (5, 30, "int"),
    "rango_max": (2.0, 20.0, "float"),
    "salida_n": (3, 25, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, don_n, atr_n, rango_max, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    # ATR conocido al cierre de la barra anterior: evita mezclar la barra
    # de ruptura en la medida de volatilidad usada para el filtro.
    atr_prior = atr.shift(1)

    highest_don = high.rolling(don_n).max()
    lowest_don = low.rolling(don_n).min()
    # Canal de ruptura y rango previo calculados sobre la MISMA ventana
    # de don_n barras anteriores (excluida la actual), para que la barra
    # de ruptura nunca contamine su propio filtro de rango contenido.
    highest_prior = highest_don.shift(1)
    lowest_prior = lowest_don.shift(1)
    range_prior = highest_prior - lowest_prior
    range_ratio = range_prior / atr_prior

    eff_salida_n = int(min(salida_n, max(don_n - 1, 1)))
    lowest_exit = low.rolling(eff_salida_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr_prior"] = atr_prior
    out["highest_prior"] = highest_prior
    out["lowest_prior"] = lowest_prior
    out["range_prior"] = range_prior
    out["range_ratio"] = range_ratio
    out["lowest_exit"] = lowest_exit
    return out


def generate_signals(df, don_n, atr_n, rango_max, salida_n, hold_max):
    ind = indicators(df, don_n, atr_n, rango_max, salida_n, hold_max)
    highest_prior = ind["highest_prior"]
    range_ratio = ind["range_ratio"]
    lowest_exit = ind["lowest_exit"]

    valid = highest_prior.notna() & range_ratio.notna() & lowest_exit.notna()
    contained = range_ratio < rango_max
    raw_entry = (df["close"] > highest_prior) & contained & valid
    raw_exit_channel = (df["close"] < lowest_exit) & valid

    re = raw_entry.to_numpy()
    rx = raw_exit_channel.to_numpy()
    n = len(df)

    entries_list = [False] * n
    exits_list = [False] * n
    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if re[i]:
                entries_list[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if rx[i] or bars_held >= hold_max:
                exits_list[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_list, index=df.index)
    exits = pd.Series(exits_list, index=df.index)
    return entries, exits