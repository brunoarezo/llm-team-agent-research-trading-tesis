import numpy as np
import pandas as pd

PARAM_SPACE = {
    "dow_mask": (1, 31, "int"),      # bitmask Lun=bit0 ... Vie=bit4; selecciona dias de la semana a operar
    "thr": (0.001, 0.015, "float"),  # retorno intradia maximo (desde la apertura) para permitir la entrada
    "atr_period": (10, 40, "int"),   # periodo del ATR (barras de 30min) usado para el stop
    "atr_mult": (0.5, 2.5, "float"), # multiplo del ATR que define la distancia del stop
}


def indicators(df, dow_mask, thr, atr_period, atr_mult):
    idx = df.index
    day = idx.normalize()

    # Retorno intradia desde la apertura de la sesion (primera barra del dia, causal)
    session_open = df.groupby(day)["open"].transform("first")
    intraday_return = df["close"] / session_open - 1.0

    # ATR causal (True Range con cierre previo, media movil hacia atras)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(atr_period), min_periods=int(atr_period)).mean()

    # Dia de la semana seleccionado via bitmask (Lun=0 ... Vie=4)
    weekday = pd.Series(idx.weekday, index=idx)
    mask = int(dow_mask)
    dow_selected = weekday.le(4) & weekday.apply(lambda d: bool((mask >> int(d)) & 1) if d <= 4 else False)

    hours = pd.Series(idx.hour, index=idx)
    minutes = pd.Series(idx.minute, index=idx)
    is_entry_time = (hours == 15) & (minutes == 30)
    is_exit_time = (hours == 16) & (minutes == 30)

    # Condicion de entrada base (sin filtro de "en posicion", eso lo decide generate_signals)
    entry_condition = dow_selected & is_entry_time & (intraday_return < thr)

    # Nivel de stop: se fija en la barra de entrada y se propaga hacia adelante SOLO dentro del mismo dia
    entry_price_raw = pd.Series(np.where(entry_condition, df["close"], np.nan), index=idx)
    entry_atr_raw = pd.Series(np.where(entry_condition, atr, np.nan), index=idx)
    entry_price_ff = entry_price_raw.groupby(day).ffill()
    entry_atr_ff = entry_atr_raw.groupby(day).ffill()
    stop_level = entry_price_ff - float(atr_mult) * entry_atr_ff

    out = pd.DataFrame(index=idx)
    out["session_open"] = session_open
    out["intraday_return"] = intraday_return
    out["atr"] = atr
    out["dow_selected"] = dow_selected.astype(int)
    out["is_entry_time"] = is_entry_time.astype(int)
    out["is_exit_time"] = is_exit_time.astype(int)
    out["entry_condition"] = entry_condition.astype(int)
    out["entry_price_ff"] = entry_price_ff
    out["stop_level"] = stop_level
    return out


def generate_signals(df, dow_mask, thr, atr_period, atr_mult):
    ind = indicators(df, dow_mask, thr, atr_period, atr_mult)

    entries = ind["entry_condition"].astype(bool)

    time_exit = ind["is_exit_time"].astype(bool)

    # Stop: la minima de la barra perfora el nivel fijado en la entrada del mismo dia,
    # solo se evalua en barras posteriores a la de entrada (entry_price_ff conocido y no es la propia entrada).
    has_open_stop = ind["entry_price_ff"].notna() & (~entries)
    stop_exit = has_open_stop & (df["low"] <= ind["stop_level"])

    exits = time_exit | stop_exit
    exits = exits.fillna(False)
    entries = entries.fillna(False)

    return entries, exits