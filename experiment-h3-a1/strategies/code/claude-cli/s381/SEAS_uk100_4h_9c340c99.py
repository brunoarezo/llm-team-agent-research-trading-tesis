import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes
    "n_ma": (10, 100, "int"),          # media móvil de tendencia primaria
    "hold_bars": (1, 12, "int"),       # barras de 4h en la posición
    "k_stop": (1.0, 5.0, "float"),     # múltiplos de ATR para el stop
}


def _atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, dia_entrada, n_ma, hold_bars, k_stop):
    close = df["close"]

    ma = close.rolling(n_ma, min_periods=n_ma).mean()
    atr = _atr(df, 14)

    dow = df.index.dayofweek
    is_target_day = pd.Series(dow == dia_entrada, index=df.index)

    # primera barra de cada día hábil objetivo
    day_id = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = day_id != day_id.shift(1)
    is_entry_bar = is_target_day & is_first_bar_of_day

    # retorno del día hábil anterior ya cerrado: close del último bar del día
    # anterior vs close del último bar de dos días antes.
    day_close = close.groupby(day_id).transform("last")
    is_last_bar_of_day = day_id != day_id.shift(-1)
    # último close conocido de cada día, propagado hacia adelante solo con info pasada
    last_known_close = close.where(is_last_bar_of_day).ffill()
    prev_day_close = last_known_close.shift(1)
    prev_day_close_2 = last_known_close.shift(2)
    prev_day_return = (prev_day_close - prev_day_close_2) / prev_day_close_2

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["prev_day_return"] = prev_day_return
    out["is_entry_bar"] = is_entry_bar.astype(float)
    out["uptrend"] = (close > ma).astype(float)
    return out


def generate_signals(df, dia_entrada, n_ma, hold_bars, k_stop):
    close = df["close"]
    ind = indicators(df, dia_entrada, n_ma, hold_bars, k_stop)

    ma = ind["ma"]
    atr = ind["atr"]
    prev_day_return = ind["prev_day_return"]
    is_entry_bar = ind["is_entry_bar"].astype(bool)

    uptrend = close > ma
    weakness = prev_day_return < 0

    entries = is_entry_bar & uptrend & weakness
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        stop_level = entry_price - k_stop * atr_vals[i] if not np.isnan(atr_vals[i]) else -np.inf

        exit_j = min(i + hold_bars, n - 1)
        # revisar stop en barras posteriores a la entrada hasta el límite de hold_bars
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            if close_vals[j] < stop_level:
                exit_j = j
                break

        exits.iloc[exit_j] = True

    return entries, exits