import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_len": (5, 25, "int"),
    "base_len": (30, 100, "int"),
    "comp_umbral": (0.4, 0.9, "float"),
    "ma_len": (20, 100, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, comp_len, base_len, comp_umbral, ma_len, stop_atr):
    tr = _true_range(df)

    rango_n = tr.rolling(comp_len).mean()
    base = tr.rolling(base_len).mean()
    ratio = rango_n / base

    compresion = ratio < comp_umbral

    max_prev = df["close"].rolling(comp_len).max().shift(1)

    ma = df["close"].rolling(ma_len).mean()

    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["rango_n"] = rango_n
    out["base"] = base
    out["ratio_compresion"] = ratio
    out["compresion"] = compresion
    out["max_prev_comp_len"] = max_prev
    out["ma_close"] = ma
    out["atr14"] = atr14
    return out


def generate_signals(df, comp_len, base_len, comp_umbral, ma_len, stop_atr):
    ind = indicators(df, comp_len, base_len, comp_umbral, ma_len, stop_atr)

    compresion_prev = ind["compresion"].shift(1).fillna(False)
    close = df["close"]

    ruptura = close > ind["max_prev_comp_len"]
    tendencia = close > ind["ma_close"]

    entries = (ruptura & tendencia & compresion_prev).fillna(False)

    expansion_consumida = ind["rango_n"] > ind["base"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    max_close_en_operacion = -np.inf

    close_vals = close.values
    atr_vals = ind["atr14"].values
    expansion_vals = expansion_consumida.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            if close_vals[i] > max_close_en_operacion:
                max_close_en_operacion = close_vals[i]

            barras_en_operacion = i - entry_idx
            atr_actual = atr_vals[i]

            stop_hit = (
                not np.isnan(atr_actual)
                and close_vals[i] < max_close_en_operacion - stop_atr * atr_actual
            )
            expansion_hit = bool(expansion_vals[i]) if not np.isnan(expansion_vals[i]) else False
            hold_max_hit = barras_en_operacion >= base_len

            if stop_hit or expansion_hit or hold_max_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                max_close_en_operacion = -np.inf
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            max_close_en_operacion = close_vals[i]

    return entries, exits