import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 22, "int"),
    "salida_barras": (2, 10, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_periodo": (7, 28, "int"),
    "min_ret_neg": (0.0, 0.5, "float"),
}


def _atr(df, atr_periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()
    return atr


def indicators(df, hora_entrada, salida_barras, tp_atr, atr_periodo, min_ret_neg):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    atr = _atr(df, atr_periodo)

    # Retorno del viernes desde la apertura del viernes hasta la barra actual
    is_friday = (dow == 4)
    friday_open = df["open"].where(is_friday).groupby(idx.normalize()).transform("first")
    friday_ret = (df["close"] - friday_open) / friday_open

    # Marca de la barra de entrada candidata (viernes, hora objetivo)
    is_entry_bar = is_friday & (hour == hora_entrada)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["friday_ret"] = friday_ret
    out["is_entry_bar"] = is_entry_bar.astype(float)
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    return out


def generate_signals(df, hora_entrada, salida_barras, tp_atr, atr_periodo, min_ret_neg):
    ind = indicators(df, hora_entrada, salida_barras, tp_atr, atr_periodo, min_ret_neg)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_entry_bar = ind["is_entry_bar"].astype(bool).to_numpy()
    friday_ret = ind["friday_ret"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()

    valid_entry = is_entry_bar & (friday_ret < -min_ret_neg) & ~np.isnan(friday_ret) & ~np.isnan(atr)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if valid_entry[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i
                entry_atr = atr[i]
        else:
            bars_since_entry = i - entry_idx
            cum_ret = (close[i] - entry_price) / entry_price
            tp_hit = (not np.isnan(entry_atr)) and entry_atr > 0 and (
                cum_ret >= tp_atr * (entry_atr / entry_price)
            )
            time_hit = bars_since_entry >= salida_barras
            if tp_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
                entry_atr = np.nan

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits