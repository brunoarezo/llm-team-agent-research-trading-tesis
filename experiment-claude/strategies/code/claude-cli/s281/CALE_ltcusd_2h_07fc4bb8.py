import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada_slot": (0, 11, "int"),      # slot -> hora UTC del domingo = slot*2 (00:00..22:00)
    "umbral_ret": (-0.05, 0.02, "float"),      # umbral del retorno del sábado (fracción, ej. -0.02 = -2%)
    "hold_bars": (6, 24, "int"),               # nº de barras de 2h que se mantiene la posición
    "min_sat_range": (0.0, 0.06, "float"),      # rango intradía mínimo del sábado como fracción del open (proxy de libro fino)
}


def _prev_day_stats(df):
    """Agrega estadísticos diarios completos y los desplaza un día calendario
    hacia adelante, de modo que en cualquier barra del día D se observe
    únicamente lo ocurrido en el día D-1 ya cerrado."""
    idx = df.index
    date_key = idx.normalize()

    daily_open = df["open"].groupby(date_key).first()
    daily_close = df["close"].groupby(date_key).last()
    daily_high = df["high"].groupby(date_key).max()
    daily_low = df["low"].groupby(date_key).min()

    daily_ret = daily_close / daily_open - 1.0
    daily_range = (daily_high - daily_low) / daily_open

    # shift(1): el valor asignado a la fecha D es el estadístico ya cerrado de D-1
    daily_ret_prev = daily_ret.shift(1)
    daily_range_prev = daily_range.shift(1)

    prev_ret_by_bar = daily_ret_prev.reindex(date_key).to_numpy()
    prev_range_by_bar = daily_range_prev.reindex(date_key).to_numpy()

    return prev_ret_by_bar, prev_range_by_bar


def indicators(df, hora_entrada_slot, umbral_ret, hold_bars, min_sat_range):
    prev_ret, prev_range = _prev_day_stats(df)

    out = pd.DataFrame(index=df.index)
    out["prev_day_return"] = prev_ret     # retorno del día calendario anterior ya cerrado
    out["prev_day_range"] = prev_range    # rango intradía del día calendario anterior ya cerrado
    out["dow"] = df.index.dayofweek       # lunes=0 ... domingo=6
    out["hour"] = df.index.hour
    out["entry_hour_target"] = int(hora_entrada_slot) * 2
    out["umbral_ret"] = umbral_ret
    out["min_sat_range"] = min_sat_range
    return out


def generate_signals(df, hora_entrada_slot, umbral_ret, hold_bars, min_sat_range):
    ind = indicators(df, hora_entrada_slot, umbral_ret, hold_bars, min_sat_range)

    entry_hour = int(hora_entrada_slot) * 2

    is_sunday = ind["dow"] == 6
    is_entry_hour = ind["hour"] == entry_hour
    # el sábado (día calendario previo al domingo) ya cerró negativo / bajo el umbral
    cond_ret = ind["prev_day_return"] < umbral_ret
    # confirmación de libro fino: el sábado tuvo un rango intradía amplio
    cond_range = ind["prev_day_range"] > min_sat_range

    entries = (is_sunday & is_entry_hour & cond_ret & cond_range).fillna(False).astype(bool)

    # salida incondicional por tiempo, hold_bars barras de 2h después de la entrada
    exits = entries.shift(int(hold_bars)).fillna(False).astype(bool)

    return entries, exits