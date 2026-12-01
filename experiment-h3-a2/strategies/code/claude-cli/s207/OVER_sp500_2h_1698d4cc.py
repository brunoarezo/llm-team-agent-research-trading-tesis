import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (12, 20, "int"),
    "umbral_ret": (0.0, 0.05, "float"),
    "atr_n": (5, 30, "int"),
    "vol_max": (0.5, 3.0, "float"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, hora_cierre, umbral_ret, atr_n, vol_max, hold_bars):
    day = df.index.normalize()

    # Ancla causal: apertura de la sesión del día en curso (constante dentro del día,
    # disponible desde la primera barra de esa jornada, sin usar barras futuras).
    day_open = df.groupby(day)["open"].transform("first")

    # Retorno acumulado de la sesión hasta el cierre de la barra actual.
    intraday_ret = df["close"] / day_open - 1.0

    # ATR causal (true range con cierre previo, media móvil hacia atrás).
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Mediana móvil de las últimas 100 barras de ATR (ventana hacia atrás, incluye la actual).
    atr_median = atr.rolling(100, min_periods=atr_n).median()

    # Barra cuya hora coincide con el último tramo de la sesión de contado americana.
    is_close_bar = (df.index.hour == hora_cierre).astype(int)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["intraday_ret"] = intraday_ret
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["atr_ratio"] = atr / atr_median
    out["is_close_bar"] = is_close_bar
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_cierre, umbral_ret, atr_n, vol_max, hold_bars):
    ind = indicators(df, hora_cierre, umbral_ret, atr_n, vol_max, hold_bars)

    is_close_bar = ind["is_close_bar"].astype(bool)
    no_sobrextension = ind["intraday_ret"] < umbral_ret
    vol_ok = ind["atr"] <= (vol_max * ind["atr_median"])

    entries = (is_close_bar & no_sobrextension & vol_ok).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits