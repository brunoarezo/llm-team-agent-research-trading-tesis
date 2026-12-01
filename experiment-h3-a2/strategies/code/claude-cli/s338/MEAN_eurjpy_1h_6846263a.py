import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (18, 23, "int"),
    "ancho_ventana": (2, 8, "int"),
    "n_ma": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, hora_ini, ancho_ventana, n_ma, k_sigma, hold_max):
    close = df["close"]
    ma = close.rolling(n_ma).mean()
    ret = close.pct_change()
    sigma = ret.rolling(n_ma).std()
    lower_band = ma - k_sigma * sigma * close

    hour = df.index.hour
    ventana = np.array(
        [((h - hora_ini) % 24) < ancho_ventana for h in hour],
        dtype=bool,
    )
    ventana = pd.Series(ventana, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sigma"] = sigma
    out["lower_band"] = lower_band
    out["en_ventana"] = ventana
    out["dist_to_ma"] = close - ma
    return out


def generate_signals(df, hora_ini, ancho_ventana, n_ma, k_sigma, hold_max):
    ind = indicators(df, hora_ini, ancho_ventana, n_ma, k_sigma, hold_max)
    close = df["close"]

    cond_extremo = close < ind["lower_band"]
    entries = cond_extremo & ind["en_ventana"]
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            reverted = close.iloc[i] >= ind["ma"].iloc[i] if not np.isnan(ind["ma"].iloc[i]) else False
            if reverted or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries.iloc[i]:
                in_position = True
                bars_in_pos = 0
                entries_after_open = True

    # Evitar entradas mientras ya se está en posición (una operación a la vez)
    in_position = False
    bars_in_pos = 0
    final_entries = pd.Series(False, index=df.index)
    final_exits = pd.Series(False, index=df.index)

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                final_entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            ma_val = ind["ma"].iloc[i]
            reverted = (not np.isnan(ma_val)) and (close.iloc[i] >= ma_val)
            if reverted or bars_in_pos >= hold_max:
                final_exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return final_entries, final_exits