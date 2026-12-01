import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "gap_k": (0.5, 3.0, "float"),
    "conf_min": (0.1, 1.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (2, 20, "int"),
}


def _build(df_a, df_b, vol_n, gap_k, conf_min, vol_mult, hold_max):
    """Cálculos comunes a indicators() y generate_signals().
    df_a = gdaxi (instrumento operado), df_b = sp500 (confirmación)."""

    close_a = df_a["close"]
    open_a = df_a["open"]
    volume_a = df_a["volume"]

    # día calendario de cada barra de gdaxi, para detectar la primera barra
    # de cada sesión europea (la barra cuyo día difiere de la anterior).
    day = pd.Series(df_a.index.normalize(), index=df_a.index)
    is_new_day = day.ne(day.shift(1)) & day.shift(1).notna()

    # cierre de la última barra del día anterior de gdaxi = barra previa,
    # por construcción, a la primera barra del día nuevo.
    prev_close_a = close_a.shift(1)
    gap = np.log(open_a / prev_close_a)

    # volatilidad de referencia: desviación típica de retornos horarios de
    # gdaxi sobre vol_n barras, excluyendo el propio retorno de la barra
    # actual (shift(1)) para no contaminar la referencia con el propio hueco.
    r = np.log(close_a / close_a.shift(1))
    vol_ref = r.rolling(vol_n).std().shift(1)

    # sp500 alineado al índice de gdaxi (solo hacia atrás, sin bfill).
    close_b = df_b["close"].reindex(df_a.index).ffill()
    prev_close_b = close_b.shift(1)
    conf_sp = np.log(close_b / prev_close_b)

    volume_ma = volume_a.rolling(100).mean()

    # condición de entrada: solo evaluable en la primera barra del día.
    cond_gap = gap < (-gap_k * vol_ref)
    cond_conf = conf_sp > (conf_min * gap)
    cond_vol = volume_a > (vol_mult * volume_ma)

    entry_signal = (
        is_new_day & cond_gap & cond_conf & cond_vol
        & vol_ref.notna() & volume_ma.notna() & conf_sp.notna()
    ).fillna(False)

    # contador de barras desde la apertura del día (0 = barra de apertura),
    # usado tanto para acotar la salida a la sesión (hold_max) como para
    # saber en qué barras puede evaluarse la salida (bars_since_open >= 1).
    bars_since_open = day.groupby(day).cumcount()

    entry_price_day = close_a.groupby(day).transform("first")
    ref_close_day = prev_close_a.groupby(day).transform("first")
    vol_ref_day = vol_ref.groupby(day).transform("first")
    day_had_entry = entry_signal.groupby(day).transform("any")

    # nivel de invalidación: si el hueco se amplía en vez de cerrarse, la
    # brecha era información y se corta la posición (constante fija, no
    # parametrizada: no escala tamaño, solo decide si se sale o no).
    stop_level = entry_price_day - 2.0 * vol_ref_day * entry_price_day

    exit_close_recovered = close_a >= ref_close_day
    exit_stop = close_a < stop_level
    exit_hold = bars_since_open >= hold_max

    exit_signal = (
        day_had_entry
        & (bars_since_open >= 1)
        & (exit_close_recovered | exit_stop | exit_hold)
    ).fillna(False)

    out = pd.DataFrame(index=df_a.index)
    out["day_ordinal"] = day.rank(method="dense")
    out["is_new_day"] = is_new_day
    out["gap"] = gap
    out["vol_ref"] = vol_ref
    out["conf_sp"] = conf_sp
    out["volume_ma"] = volume_ma
    out["cond_gap"] = cond_gap
    out["cond_conf"] = cond_conf
    out["cond_vol"] = cond_vol
    out["entry_signal"] = entry_signal
    out["bars_since_open"] = bars_since_open
    out["entry_price_day"] = entry_price_day
    out["ref_close_day"] = ref_close_day
    out["stop_level"] = stop_level
    out["day_had_entry"] = day_had_entry
    out["exit_close_recovered"] = exit_close_recovered
    out["exit_stop"] = exit_stop
    out["exit_hold"] = exit_hold
    out["exit_signal"] = exit_signal
    return out


def indicators(df_a, df_b, vol_n, gap_k, conf_min, vol_mult, hold_max):
    return _build(df_a, df_b, vol_n, gap_k, conf_min, vol_mult, hold_max)


def generate_signals(df_a, df_b, vol_n, gap_k, conf_min, vol_mult, hold_max):
    ind = _build(df_a, df_b, vol_n, gap_k, conf_min, vol_mult, hold_max)

    entries_long = ind["entry_signal"].astype(bool)
    exits_long = ind["exit_signal"].astype(bool)

    # Solo largo del spread (largo gdaxi / corto sp500 en la ejecución del
    # motor): nunca se opera el lado corto, tal como exige la idea.
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short