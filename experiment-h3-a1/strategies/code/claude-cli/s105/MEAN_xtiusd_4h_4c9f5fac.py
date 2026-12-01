import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (3, 15, "int"),
    "ret_k": (1.0, 4.0, "float"),
    "atr_n": (7, 30, "int"),
    "vol_n": (10, 50, "int"),
    "hold_max": (5, 60, "int"),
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


def indicators(df, n_bars, ret_k, atr_n, vol_n, hold_max):
    tr = _true_range(df)
    tr_prev = tr.shift(1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # retorno acumulado de las ultimas n_bars barras cerradas (magnitud en precio,
    # comparable directamente con ATR que tambien esta en precio)
    cum_return = df["close"] - df["close"].shift(n_bars)

    vol_mean = df["volume"].rolling(vol_n, min_periods=vol_n).mean()

    # nivel de ruptura: maximo de las n_bars barras PREVIAS a la barra actual
    # (no incluye la barra actual, evita lookahead)
    prior_high = df["high"].shift(1).rolling(n_bars, min_periods=n_bars).max()

    # media movil de precio con ventana atr_n, referencia de salida por reversion a la media
    close_ma = df["close"].rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(
        {
            "tr": tr,
            "tr_prev": tr_prev,
            "atr": atr,
            "cum_return": cum_return,
            "ret_threshold": -ret_k * atr,
            "volume": df["volume"],
            "vol_mean": vol_mean,
            "prior_high": prior_high,
            "close_ma": close_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_bars, ret_k, atr_n, vol_n, hold_max):
    ind = indicators(df, n_bars, ret_k, atr_n, vol_n, hold_max)

    # 1) caida acumulada de n_bars barras superior a ret_k veces el ATR
    cond_drop = ind["cum_return"] < ind["ret_threshold"]

    # 2) volumen de la ultima barra cerrada por debajo de su media (agotamiento de flujo)
    cond_vol_contract = ind["volume"] < ind["vol_mean"]

    # 3) rango verdadero de la ultima barra menor que el de la barra anterior
    cond_range_contract = ind["tr"] < ind["tr_prev"]

    raw_entries = (cond_drop & cond_vol_contract & cond_range_contract).fillna(False)

    # condiciones de salida recalculadas barra a barra
    exit_breakout = (df["close"] > ind["prior_high"]).fillna(False)
    exit_mean = (df["close"] > ind["close_ma"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    raw_entries_vals = raw_entries.to_numpy()
    exit_breakout_vals = exit_breakout.to_numpy()
    exit_mean_vals = exit_mean.to_numpy()

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entries_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_breakout_vals[i] or exit_mean_vals[i] or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits