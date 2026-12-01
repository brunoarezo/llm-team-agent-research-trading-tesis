import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_umbral": (0.005, 0.04, "float"),
    "vol_mult": (1.1, 3.0, "float"),
    "vol_n": (5, 40, "int"),
    "tp_pct": (0.005, 0.04, "float"),
}


def indicators(df, ret_umbral, vol_mult, vol_n, tp_pct):
    idx = df.index
    date = pd.Series(idx, index=idx).dt.date

    session_open = df["open"].groupby(date).transform("first")
    session_ret = df["close"] / session_open - 1.0

    is_last_bar = date != date.shift(-1)
    # no usar shift(-1) hacia adelante (mira el futuro). Reconstruir sin mirar adelante:
    is_last_bar = pd.Series(False, index=idx)
    grp = pd.Series(date.values, index=idx)
    last_positions = grp.groupby(grp.values).apply(lambda s: s.index[-1])
    is_last_bar.loc[last_positions.values] = True

    vol_avg = df["volume"].rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = df["volume"] / vol_avg

    is_first_bar = pd.Series(False, index=idx)
    first_positions = grp.groupby(grp.values).apply(lambda s: s.index[0])
    is_first_bar.loc[first_positions.values] = True

    out = pd.DataFrame(index=idx)
    out["session_ret"] = session_ret
    out["vol_ratio"] = vol_ratio
    out["is_last_bar"] = is_last_bar.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    return out


def generate_signals(df, ret_umbral, vol_mult, vol_n, tp_pct):
    ind = indicators(df, ret_umbral, vol_mult, vol_n, tp_pct)

    is_last_bar = ind["is_last_bar"] > 0
    is_first_bar = ind["is_first_bar"] > 0
    session_ret = ind["session_ret"]
    vol_ratio = ind["vol_ratio"]

    entries = is_last_bar & (session_ret < -ret_umbral) & (vol_ratio > vol_mult)

    idx = df.index
    exits = pd.Series(False, index=idx)

    entry_positions = np.where(entries.values)[0]
    n = len(idx)

    for pos in entry_positions:
        entry_price = df["close"].iloc[pos]
        tp_price = entry_price * (1.0 + tp_pct)

        # buscar la primera barra de la siguiente sesión regular (siguiente barra
        # marcada como is_first_bar tras la entrada)
        target_pos = None
        for j in range(pos + 1, n):
            if is_first_bar.iloc[j]:
                target_pos = j
                break
        if target_pos is None:
            continue

        # salida por take-profit si el high de esa primera barra supera tp_price
        if df["high"].iloc[target_pos] >= tp_price:
            exits.iloc[target_pos] = True
        else:
            exits.iloc[target_pos] = True

    return entries, exits