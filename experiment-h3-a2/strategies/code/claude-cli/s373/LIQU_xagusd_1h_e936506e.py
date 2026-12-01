import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),
    "rango_barras": (20, 150, "int"),
    "umbral_cierre_bajo": (0.1, 0.6, "float"),
    "hold_bars": (12, 72, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}


def indicators(df, hora_cierre, rango_barras, umbral_cierre_bajo, hold_bars, tp_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de las ultimas `rango_barras` barras, mirando solo hacia atras.
    roll_low = low.rolling(rango_barras, min_periods=rango_barras).min()
    roll_high = high.rolling(rango_barras, min_periods=rango_barras).max()
    rango = (roll_high - roll_low).replace(0, np.nan)

    cierre_pos = (close - roll_low) / rango

    # ATR de `rango_barras` barras (True Range usando solo barras pasadas).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(rango_barras, min_periods=rango_barras).mean()

    # Identificacion del "cierre semanal" (viernes a la hora indicada) usando
    # exclusivamente la marca de tiempo de la propia barra: ningun shift(-1)
    # ni comparacion con la semana ISO de la barra siguiente.
    idx = df.index
    es_viernes_cierre = (idx.dayofweek == 4) & (idx.hour == hora_cierre)
    es_viernes_cierre = pd.Series(es_viernes_cierre, index=idx)

    out = pd.DataFrame(
        {
            "roll_low": roll_low,
            "roll_high": roll_high,
            "cierre_pos": cierre_pos,
            "atr": atr,
            "es_viernes_cierre": es_viernes_cierre.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, rango_barras, umbral_cierre_bajo, hold_bars, tp_atr):
    ind = indicators(df, hora_cierre, rango_barras, umbral_cierre_bajo, hold_bars, tp_atr)

    cierre_pos = ind["cierre_pos"]
    atr = ind["atr"]
    es_viernes_cierre = ind["es_viernes_cierre"] > 0.5

    señal_bruta = (es_viernes_cierre & (cierre_pos < umbral_cierre_bajo)).fillna(False)

    close = df["close"].to_numpy()
    señal_arr = señal_bruta.to_numpy()
    atr_arr = atr.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            precio = close[i]
            objetivo_tp = (
                entry_price + tp_atr * entry_atr
                if not math.isnan(entry_atr)
                else np.inf
            )
            if precio >= objetivo_tp:
                exits[i] = True
                in_position = False
            elif bars_held >= hold_bars:
                exits[i] = True
                in_position = False
        else:
            if señal_arr[i] and not math.isnan(atr_arr[i]):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_arr[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits