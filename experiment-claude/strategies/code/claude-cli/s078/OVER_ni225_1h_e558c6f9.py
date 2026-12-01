import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (3, 10, "int"),     # hora UTC del cierre de la sesion de contado de Tokio
    "hora_apertura": (0, 10, "int"),   # hora UTC de la reapertura de la sesion siguiente
    "hold_bars": (1, 8, "int"),        # barras a mantener la posicion tras la reapertura
    "max_ret_sesion": (0.5, 3.0, "float"),  # techo de subida de la sesion en multiplos de ATR
    "atr_period": (10, 30, "int"),     # ventana del ATR usado como filtro de volatilidad
}


def indicators(df, hora_cierre, hora_apertura, hold_bars, max_ret_sesion, atr_period):
    hour = df.index.hour

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    day_key = pd.Series(df.index.date, index=df.index)
    session_open = df.groupby(day_key)["open"].transform("first")
    session_chg = df["close"] - session_open
    session_ratio = session_chg / atr

    is_close_bar = pd.Series((hour == hora_cierre).astype(float), index=df.index)
    is_reopen_bar = pd.Series((hour == hora_apertura).astype(float), index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "session_open": session_open,
            "session_chg": session_chg,
            "session_ratio": session_ratio,
            "is_close_bar": is_close_bar,
            "is_reopen_bar": is_reopen_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_apertura, hold_bars, max_ret_sesion, atr_period):
    ind = indicators(df, hora_cierre, hora_apertura, hold_bars, max_ret_sesion, atr_period)

    valid = ind["atr"].notna() & ind["session_chg"].notna()
    no_rally = ind["session_chg"] <= (max_ret_sesion * ind["atr"])
    is_close_bar = ind["is_close_bar"] == 1.0

    entries = (is_close_bar & no_rally & valid).fillna(False)

    reopen_mask = ind["is_reopen_bar"] == 1.0
    exits = reopen_mask.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)
    exits = exits & ~entries

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits