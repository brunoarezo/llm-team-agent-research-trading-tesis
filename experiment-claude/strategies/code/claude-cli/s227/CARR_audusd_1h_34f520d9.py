import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (19, 23, "int"),
    "n_barras_previas": (2, 12, "int"),
    "umbral_ret": (-0.010, 0.002, "float"),
    "hold_bars": (6, 20, "int"),
}


def indicators(df, hora_entrada, n_barras_previas, umbral_ret, hold_bars):
    close = df["close"]

    ret_previo = close / close.shift(n_barras_previas) - 1.0
    hora = df.index.hour
    en_tramo_rollover = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_previo"] = ret_previo
    out["en_tramo_rollover"] = en_tramo_rollover.astype(float)
    out["umbral_ret"] = umbral_ret
    return out


def generate_signals(df, hora_entrada, n_barras_previas, umbral_ret, hold_bars):
    ind = indicators(df, hora_entrada, n_barras_previas, umbral_ret, hold_bars)

    ret_previo_valido = ind["ret_previo"].notna()
    condicion_no_perseguir = ind["ret_previo"] <= umbral_ret
    en_tramo = ind["en_tramo_rollover"] == 1.0

    entries = en_tramo & condicion_no_perseguir & ret_previo_valido
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.to_numpy()]
    exit_positions = entry_positions + hold_bars

    exits_arr = np.zeros(n, dtype=bool)
    valid_exit = exit_positions[exit_positions < n]
    exits_arr[valid_exit] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits