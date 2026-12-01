import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 12, "int"),
    "n_barras_caida": (2, 10, "int"),
    "umbral_atr": (0.5, 3.0, "float"),
    "hold_bars": (2, 15, "int"),
}


def _atr(df, periodo=24):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def indicators(df, hora_entrada, n_barras_caida, umbral_atr, hold_bars):
    atr = _atr(df, 24)
    ret_caida = df["close"] / df["close"].shift(n_barras_caida) - 1.0
    caida_en_unidades_atr = (df["close"] - df["close"].shift(n_barras_caida)) / atr
    hora_cierre = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_caida"] = ret_caida
    out["caida_en_unidades_atr"] = caida_en_unidades_atr
    out["hora_cierre"] = hora_cierre
    return out


def generate_signals(df, hora_entrada, n_barras_caida, umbral_atr, hold_bars):
    atr = _atr(df, 24)
    caida_en_unidades_atr = (df["close"] - df["close"].shift(n_barras_caida)) / atr
    hora_cierre = pd.Series(df.index.hour, index=df.index)

    condicion_hora = hora_cierre == hora_entrada
    condicion_caida = caida_en_unidades_atr < -umbral_atr

    entries_raw = condicion_hora & condicion_caida
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = atr.values
    entry_idx_list = np.where(entries_raw.values)[0]

    in_position = False
    exit_target_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_set = set(entry_idx_list.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_vals[i]
                exit_target_idx = i + hold_bars
        else:
            recovered = False
            if not math.isnan(entry_atr) and entry_atr > 0:
                if (close[i] - entry_price) >= umbral_atr * entry_atr:
                    recovered = True
            if i >= exit_target_idx or recovered:
                exits_arr[i] = True
                in_position = False
                exit_target_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits