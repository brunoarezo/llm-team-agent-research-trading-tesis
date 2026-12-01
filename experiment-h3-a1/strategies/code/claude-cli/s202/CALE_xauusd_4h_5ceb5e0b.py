import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (1, 10, "int"),        # barras 4h que se mantiene la posicion
    "retro_umbral": (-0.05, 0.05, "float"),  # retorno max desde el cierre del miercoles para entrar
    "stop_atr": (0.5, 4.0, "float"),    # multiplo de ATR para el stop
    "atr_period": (7, 21, "int"),       # periodo del ATR
    "close_hour": (14.0, 23.0, "float"),  # hora (grid 4h) considerada cierre semanal del viernes
}


def _grid_hour(close_hour):
    # Redondea la hora de cierre semanal al grid de 4h (0,4,8,...,20).
    return (int(close_hour) // 4) * 4


def indicators(df, hold_bars, retro_umbral, stop_atr, atr_period, close_hour):
    idx = df.index
    day = pd.Series(idx.dayofweek, index=idx)   # 0=lunes ... 4=viernes, dato del propio timestamp, no futuro
    hour = pd.Series(idx.hour, index=idx)

    iso = idx.isocalendar()  # year/week/day por cada barra, deriva solo del timestamp de esa barra
    iso_year = iso["year"]
    iso_week = iso["week"]

    # Cierre del miercoles de la semana en curso, propagado hacia adelante SOLO dentro
    # de la misma semana y usando unicamente barras ya cerradas (ffill = pasado -> presente).
    wed_close_only = df["close"].where(day == 2)
    wed_close = wed_close_only.groupby([iso_year, iso_week]).ffill()

    retro = (df["close"] - wed_close) / wed_close

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(int(atr_period), min_periods=int(atr_period)).mean()

    out = pd.DataFrame(index=idx)
    out["day"] = day.astype(float)
    out["hour"] = hour.astype(float)
    out["wed_close"] = wed_close
    out["retro"] = retro
    out["atr"] = atr
    return out


def generate_signals(df, hold_bars, retro_umbral, stop_atr, atr_period, close_hour):
    ind = indicators(df, hold_bars, retro_umbral, stop_atr, atr_period, close_hour)

    day = df.index.dayofweek
    hour = df.index.hour

    # La hora objetivo de entrada es un dato de calendario fijo (deducido de los parametros,
    # no de la propia serie), por lo que nunca requiere conocer barras futuras de la semana.
    grid_hour = _grid_hour(close_hour)
    entry_hour = (grid_hour - int(hold_bars) * 4) % 24

    candidate = (
        (day == 4)
        & (hour == entry_hour)
        & (ind["retro"] < retro_umbral)
        & ind["wed_close"].notna()
    )

    close = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    cand_vals = candidate.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    atr_at_entry = 0.0
    bars_since_entry = 0

    for i in range(n):
        # Todo lo usado aqui (close[i], atr_vals[i], cand_vals[i]) es informacion
        # disponible en la barra i cerrada; no se mira ninguna barra posterior.
        if in_position:
            bars_since_entry += 1
            stop_level = entry_price - stop_atr * atr_at_entry
            hit_stop = close[i] <= stop_level
            time_exit = bars_since_entry >= int(hold_bars)
            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
        else:
            if cand_vals[i] and not np.isnan(atr_vals[i]):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                atr_at_entry = atr_vals[i]
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s