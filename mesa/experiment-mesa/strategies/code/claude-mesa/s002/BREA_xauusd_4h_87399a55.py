import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_canal": (5, 20, "int"),
    "base_mult": (0.8, 3.2, "float"),
    "hold_bars": (2, 4, "int"),
}

_OPERABLE_HOURS = {4, 8, 12, 16, 20}


def _operable_mask(df):
    return df.index.hour.isin(_OPERABLE_HOURS)


def indicators(df, n_canal, base_mult, hold_bars):
    op_mask = _operable_mask(df)

    close_op = df["close"].where(op_mask)
    high_op = df["high"].where(op_mask)
    low_op = df["low"].where(op_mask)
    range_op = (df["high"] - df["low"]).where(op_mask)

    close_s = close_op.dropna()
    low_s = low_op.dropna()
    range_s = range_op.dropna()

    nivel_s = close_s.rolling(window=n_canal, min_periods=n_canal).max().shift(1)
    min_low_s = low_s.rolling(window=n_canal, min_periods=n_canal).min().shift(1)
    rango_medio_s = range_s.rolling(window=n_canal, min_periods=n_canal).mean().shift(1)

    profundidad_base_s = nivel_s - min_low_s
    umbral_s = base_mult * rango_medio_s * math.sqrt(n_canal / 10.0)

    close_prev_s = close_s.shift(1)

    nivel = nivel_s.reindex(df.index)
    profundidad_base = profundidad_base_s.reindex(df.index)
    umbral = umbral_s.reindex(df.index)
    rango_medio = rango_medio_s.reindex(df.index)
    close_prev = close_prev_s.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out["nivel"] = nivel
    out["profundidad_base"] = profundidad_base
    out["umbral_profundidad"] = umbral
    out["rango_medio"] = rango_medio
    out["close_prev_operable"] = close_prev
    out["operable"] = op_mask
    return out


def generate_signals(df, n_canal, base_mult, hold_bars):
    ind = indicators(df, n_canal, base_mult, hold_bars)
    op_mask = ind["operable"].values

    close = df["close"].values
    nivel = ind["nivel"].values
    profundidad_base = ind["profundidad_base"].values
    umbral = ind["umbral_profundidad"].values
    close_prev = ind["close_prev_operable"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    op_idx = np.where(op_mask)[0]

    in_position = False
    bars_since_entry = 0
    nivel_congelado = np.nan

    for pos in op_idx:
        if not in_position:
            cond_break = (
                not np.isnan(nivel[pos])
                and not np.isnan(close[pos])
                and close[pos] > nivel[pos]
            )
            cond_first_break = (
                not np.isnan(close_prev[pos])
                and close_prev[pos] <= nivel[pos]
            )
            cond_depth = (
                not np.isnan(profundidad_base[pos])
                and not np.isnan(umbral[pos])
                and profundidad_base[pos] >= umbral[pos]
            )

            if cond_break and cond_first_break and cond_depth:
                entries[pos] = True
                in_position = True
                bars_since_entry = 0
                nivel_congelado = nivel[pos]
        else:
            bars_since_entry += 1

            invalidado = close[pos] < nivel_congelado

            if invalidado:
                exits[pos] = True
                in_position = False
                nivel_congelado = np.nan
            elif bars_since_entry >= hold_bars:
                exits[pos] = True
                in_position = False
                nivel_congelado = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s