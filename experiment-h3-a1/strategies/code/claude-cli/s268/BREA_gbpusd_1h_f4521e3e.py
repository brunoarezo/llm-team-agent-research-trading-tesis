import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "pct_compresion": (10.0, 40.0, "float"),
    "mult_tics": (1.1, 3.0, "float"),
    "salida_n": (5, 40, "int"),
    "hold_max": (10, 150, "int"),
}


def indicators(df, n, pct_compresion, mult_tics, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango_n = high.rolling(n, min_periods=n).max() - low.rolling(n, min_periods=n).min()

    pct_rank = rango_n.rolling(500, min_periods=n).apply(
        lambda x: (x[-1] <= x).mean() * 100.0, raw=True
    )

    max_prev_n = high.shift(1).rolling(n, min_periods=n).max()

    vol_media_n = volume.rolling(n, min_periods=n).mean()
    vol_media_prev = vol_media_n.shift(1)

    compresion = pct_rank <= pct_compresion
    compresion_prev = compresion.shift(1).fillna(False).astype(bool)

    ruptura = close > max_prev_n
    expansion_tics = volume > (mult_tics * vol_media_prev)

    ma_salida = close.rolling(salida_n, min_periods=salida_n).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_n"] = rango_n
    out["pct_rank"] = pct_rank
    out["max_prev_n"] = max_prev_n
    out["vol_media_prev"] = vol_media_prev
    out["compresion_prev"] = compresion_prev
    out["ruptura"] = ruptura
    out["expansion_tics"] = expansion_tics
    out["ma_salida"] = ma_salida
    return out


def generate_signals(df, n, pct_compresion, mult_tics, salida_n, hold_max):
    ind = indicators(df, n, pct_compresion, mult_tics, salida_n, hold_max)

    entries = (
        ind["compresion_prev"]
        & ind["ruptura"]
        & ind["expansion_tics"]
    ).fillna(False)

    close = df["close"]
    salida_ma = (close < ind["ma_salida"]).fillna(False)

    entries_idx = np.where(entries.to_numpy())[0]
    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    salida_ma_arr = salida_ma.to_numpy()

    in_position = False
    bars_in_pos = 0
    entry_positions = set(entries_idx.tolist())

    for i in range(n_bars):
        if not in_position:
            if i in entry_positions:
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if salida_ma_arr[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits