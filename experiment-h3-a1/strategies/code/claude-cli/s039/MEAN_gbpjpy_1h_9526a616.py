import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "k_ext": (0.05, 0.35, "float"),
    "atr_mult": (1.0, 3.0, "float"),
    "n_ma": (10, 60, "int"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, n_rango, k_ext, atr_mult, n_ma, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    roll_max = high.rolling(n_rango).max()
    roll_min = low.rolling(n_rango).min()
    rango = (roll_max - roll_min).replace(0, np.nan)

    pos_en_rango = (close - roll_min) / rango

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(n_rango).mean()
    tr_atr_ratio = tr / atr.replace(0, np.nan)

    ma = close.rolling(n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["rango"] = rango
    out["pos_en_rango"] = pos_en_rango
    out["tr"] = tr
    out["atr"] = atr
    out["tr_atr_ratio"] = tr_atr_ratio
    out["ma"] = ma
    out["close_below_ma"] = close < ma

    return out


def generate_signals(df, n_rango, k_ext, atr_mult, n_ma, hold_bars):
    ind = indicators(df, n_rango, k_ext, atr_mult, n_ma, hold_bars)
    close = df["close"]

    cond_extremo = ind["pos_en_rango"] < k_ext
    cond_capitulacion = ind["tr_atr_ratio"] > atr_mult
    cond_bajo_ma = ind["close_below_ma"]

    valid = ind["rango"].notna() & ind["atr"].notna() & ind["ma"].notna()

    entries = (cond_extremo & cond_capitulacion & cond_bajo_ma & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    ma_arr = ind["ma"].to_numpy()

    in_position = False
    bars_in_pos = 0
    pos_start = -1

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                bars_in_pos = 0
                pos_start = i
        else:
            bars_in_pos += 1
            recupera_ma = (not np.isnan(ma_arr[i])) and (close_arr[i] >= ma_arr[i])
            tiempo_agotado = bars_in_pos >= hold_bars
            if recupera_ma or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                # permitir reentrada en la misma barra de salida si vuelve a cumplirse
                if i in entry_set and i != pos_start:
                    in_position = True
                    bars_in_pos = 0
                    pos_start = i

    return entries, exits