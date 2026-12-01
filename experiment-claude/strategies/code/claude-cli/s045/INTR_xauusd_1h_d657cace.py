import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ref": (0, 23, "int"),
    "k_ret": (0.3, 2.5, "float"),
    "median_window": (30, 200, "int"),
    "hold_bars": (1, 12, "int"),
    "k_stop": (0.5, 4.0, "float"),
}


def _atr(df, period=20):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, hora_ref, k_ret, median_window, hold_bars, k_stop):
    open_ = df["open"]
    close = df["close"]

    hora_ref_i = int(round(hora_ref))
    median_window_i = max(int(round(median_window)), 2)

    body_ret = (close - open_) / open_
    abs_ret = body_ret.abs()
    bullish = (close > open_).astype(float)

    is_ref_hour = pd.Series(df.index.hour == hora_ref_i, index=df.index)

    # Mediana causal del |retorno| en ocurrencias PREVIAS de la misma hora
    # (no incluye la barra actual, evita lookahead).
    sub = abs_ret[is_ref_hour]
    med_sub = sub.shift(1).rolling(median_window_i, min_periods=median_window_i).median()

    median_ref = pd.Series(np.nan, index=df.index)
    median_ref.loc[med_sub.index] = med_sub.values

    atr = _atr(df, 20)

    out = pd.DataFrame(index=df.index)
    out["body_ret"] = body_ret
    out["abs_ret"] = abs_ret
    out["bullish"] = bullish
    out["is_ref_hour"] = is_ref_hour.astype(float)
    out["median_ref"] = median_ref
    out["atr20"] = atr
    return out


def generate_signals(df, hora_ref, k_ret, median_window, hold_bars, k_stop):
    ind = indicators(df, hora_ref, k_ret, median_window, hold_bars, k_stop)

    is_ref_hour = ind["is_ref_hour"] > 0.5
    bullish = ind["bullish"] > 0.5
    median_valid = ind["median_ref"].notna()
    strong_move = ind["abs_ret"] > (k_ret * ind["median_ref"])

    # Condición evaluada en la barra B (ya cerrada): sube y con retorno
    # inusualmente grande respecto a la mediana histórica a esa hora.
    entry_condition_B = is_ref_hour & bullish & median_valid & strong_move
    entry_condition_B = entry_condition_B.fillna(False)

    # Se entra en la apertura de la barra SIGUIENTE a B -> shift hacia
    # adelante (no shift(-1), no hay lookahead: usa info ya conocida al
    # cierre de B).
    entries = entry_condition_B.shift(1).fillna(False).astype(bool)

    open_arr = df["open"].values
    close_arr = df["close"].values
    atr_arr = ind["atr20"].values
    entries_arr = entries.values
    n = len(df)

    hold_bars_i = max(int(round(hold_bars)), 1)

    exits = np.zeros(n, dtype=bool)
    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            atr_i = atr_arr[i]
            stop_hit = (not np.isnan(atr_i)) and (
                close_arr[i] < entry_price - k_stop * atr_i
            )
            time_exit = bars_since_entry >= hold_bars_i
            if stop_hit or time_exit:
                exits[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = open_arr[i]
            entry_idx = i

    exits = pd.Series(exits, index=df.index)

    return entries, exits