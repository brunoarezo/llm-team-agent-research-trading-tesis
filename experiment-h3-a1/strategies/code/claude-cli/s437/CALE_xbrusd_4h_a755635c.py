import pandas as pd
import numpy as np

# PARAM_SPACE:
#   entry_offset: cuántas barras de 4h antes del cierre semanal (viernes) se entra.
#                 offset=1 -> última barra del viernes (hora 20), offset=2 -> hora 16, etc.
#   exit_offset:  cuántas barras de 4h después de la reapertura (lunes hora 0) se sale
#                 por calendario (offset=1 -> primera barra tras la reapertura).
#   dip_bars:     ventana (en barras de 4h) para medir el retorno reciente que confirma el
#                 "descuento" previo a la entrada.
#   dip_thresh:   umbral máximo (negativo o cero) de ese retorno para permitir la entrada.
PARAM_SPACE = {
    "entry_offset": (1, 6, "int"),
    "exit_offset": (1, 8, "int"),
    "dip_bars": (2, 20, "int"),
    "dip_thresh": (-0.04, 0.01, "float"),
}


def _week_hour_fields(index):
    # weekday/hour son propiedades del propio timestamp de la barra (conocidas en el
    # momento en que esa barra se forma); no dependen de barras futuras ni de cuántas
    # barras existan más adelante en la semana.
    weekday = pd.Series(index.weekday, index=index)
    hour = pd.Series(index.hour, index=index)
    return weekday, hour


def indicators(df, entry_offset, exit_offset, dip_bars, dip_thresh):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    # ATR(14) causal (true range con cierre previo, media móvil hacia atrás).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr_median250 = atr14.rolling(250, min_periods=50).median()
    atr_prev = atr14.shift(1)  # ATR conocido antes de que abra la barra actual

    # Retorno reciente (descuento) usando solo barras pasadas.
    ret_dip = close.pct_change(dip_bars)

    weekday, hour = _week_hour_fields(df.index)

    # Hora objetivo del viernes para la entrada: offset=1 -> última barra del día
    # (hora 20 en una rejilla 0,4,8,12,16,20), offset=2 -> hora 16, etc.
    entry_hour_val = 20 - (int(entry_offset) - 1) * 4
    entry_hour_val = max(entry_hour_val, 0)
    is_entry_bar = (weekday == 4) & (hour == entry_hour_val)

    # Hora/día objetivo tras la reapertura (lunes hora 0 = primera barra de la semana).
    hours_after = (int(exit_offset) - 1) * 4
    day_offset, hour_target = divmod(hours_after, 24)
    exit_weekday = 0 + day_offset
    is_exit_scheduled = (weekday == exit_weekday) & (hour == hour_target)

    reopen_bar = (weekday == 0) & (hour == 0)

    gap = open_ - prev_close
    gap_favorable = gap > atr_prev

    out = pd.DataFrame(index=df.index)
    out["ret_dip"] = ret_dip
    out["atr14"] = atr14
    out["atr_median250"] = atr_median250
    out["atr_prev"] = atr_prev
    out["gap"] = gap
    out["weekday"] = weekday
    out["hour"] = hour
    out["is_entry_bar"] = is_entry_bar.astype(float)
    out["is_exit_scheduled"] = is_exit_scheduled.astype(float)
    out["reopen_bar"] = reopen_bar.astype(float)
    out["gap_favorable"] = gap_favorable.astype(float)
    return out


def generate_signals(df, entry_offset, exit_offset, dip_bars, dip_thresh):
    ind = indicators(df, entry_offset, exit_offset, dip_bars, dip_thresh)

    is_entry_bar = ind["is_entry_bar"] == 1.0
    is_exit_scheduled = ind["is_exit_scheduled"] == 1.0
    reopen_bar = ind["reopen_bar"] == 1.0
    gap_favorable = ind["gap_favorable"] == 1.0

    atr_ok = ind["atr14"] <= 2.5 * ind["atr_median250"]
    dip_ok = ind["ret_dip"] <= dip_thresh

    entries = is_entry_bar & dip_ok & atr_ok
    exits = is_exit_scheduled | (reopen_bar & gap_favorable)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits