import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, ma_n, hold_bars):
    ma = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_over_ma"] = df["close"] - ma
    out["dayofweek"] = dow
    return out


def generate_signals(df, ma_n, hold_bars):
    ma = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # lunes=0, martes=1, miércoles=2, jueves=3 -> permitido; viernes=4 excluido
    is_mon_to_thu = dow.isin([0, 1, 2, 3])
    above_ma = df["close"] > ma

    entries = (is_mon_to_thu & above_ma).fillna(False)

    # Salida por tiempo: hold_bars barras después de la entrada.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits