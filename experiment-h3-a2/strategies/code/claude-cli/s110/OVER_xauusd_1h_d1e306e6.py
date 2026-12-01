import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "ventana_dia": (4, 12, "int"),
    "umbral_ret": (0.005, 0.04, "float"),
    "hold_bars": (5, 14, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, ventana_dia):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(ventana_dia, min_periods=ventana_dia).mean()


def indicators(df, hora_entrada, ventana_dia, umbral_ret, hold_bars, stop_atr):
    close = df["close"]

    # Retorno acumulado de las ultimas 'ventana_dia' barras ya cerradas
    # (excluye la barra actual: se calcula sobre close.shift(1)).
    ret_tramo = close.shift(1) / close.shift(1 + ventana_dia) - 1.0

    atr = _atr(df, ventana_dia)

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_entrada = (hora == hora_entrada).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_tramo"] = ret_tramo
    out["atr"] = atr
    out["hora"] = hora
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, hora_entrada, ventana_dia, umbral_ret, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, ventana_dia, umbral_ret, hold_bars, stop_atr)
    close = df["close"]
    n = len(df)

    es_hora_entrada = ind["es_hora_entrada"].astype(bool)
    ret_ok = ind["ret_tramo"] >= -umbral_ret

    entries_cond = (es_hora_entrada & ret_ok).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = ind["atr"].values
    entry_idx_list = np.where(entries_cond.values)[0]

    in_position = False
    entry_i = -1
    entry_price = np.nan
    atr_at_entry = np.nan

    entry_set = set(entry_idx_list.tolist())

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            forced_stop = False
            if not math.isnan(atr_at_entry):
                if close_vals[i] <= entry_price - stop_atr * atr_at_entry:
                    forced_stop = True
            if bars_held >= hold_bars or forced_stop:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                entry_price = np.nan
                atr_at_entry = np.nan
                continue

        if not in_position and i in entry_set:
            entries.iloc[i] = True
            in_position = True
            entry_i = i
            entry_price = close_vals[i]
            atr_at_entry = atr_vals[i]

    return entries, exits