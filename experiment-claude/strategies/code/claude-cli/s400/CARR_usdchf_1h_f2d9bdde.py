import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (6, 22, "int"),
    "hold_bars": (1, 8, "int"),
    "lookback_ret": (2, 20, "int"),
    "atr_n": (6, 36, "int"),
    "atr_mult": (1.0, 2.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, hold_bars, lookback_ret, atr_n, atr_mult):
    close = df["close"]

    ret_lookback = close.pct_change(lookback_ret)

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median_100 = atr.rolling(100, min_periods=1).median()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_median_100"] = atr_median_100
    out["ret_lookback"] = ret_lookback
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, hold_bars, lookback_ret, atr_n, atr_mult):
    ind = indicators(df, hora_entrada, hold_bars, lookback_ret, atr_n, atr_mult)

    # Todas las condiciones se evaluan sobre barras ya cerradas (no se usa
    # la barra actual sin cerrar: ret_lookback, atr y atr_median_100 estan
    # construidos con pct_change/rolling que solo miran hacia atras, y se
    # evaluan en el cierre de la barra actual, que es la barra de entrada
    # ya cerrada al momento de decidir).
    is_entry_hour = ind["hour"] == hora_entrada
    ret_ok = ind["ret_lookback"] >= 0
    atr_ok = ind["atr"] <= (atr_mult * ind["atr_median_100"])

    valid = ind["atr"].notna() & ind["atr_median_100"].notna() & ind["ret_lookback"].notna()

    entries = is_entry_hour & ret_ok & atr_ok & valid
    entries = entries.fillna(False)

    # Salida: hold_bars barras despues de la entrada.
    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits