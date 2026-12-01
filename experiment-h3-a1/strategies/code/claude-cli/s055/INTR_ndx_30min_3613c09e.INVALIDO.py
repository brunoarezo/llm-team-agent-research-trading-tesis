import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_umbral": (0.1, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "ret_stop": (0.5, 3.0, "float"),
}

_ENTRY_MIN = 19 * 60   # 19:00 (aprox. 2h antes del cierre de contado)
_EXIT_MIN = 21 * 60    # 21:00 (cierre de contado americano)


def indicators(df, ret_umbral, atr_n, vol_mult, vol_n, ret_stop):
    idx = df.index
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    date = idx.normalize()
    minute = np.asarray(idx.hour * 60 + idx.minute, dtype=int)

    # --- ATR causal (usa solo la barra actual y anteriores) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # --- Variacion de precio desde la apertura americana ---
    # "first" toma el valor de la primera barra del dia, que siempre ocurre
    # ANTES (en el tiempo) que cualquier otra barra de esa misma sesion,
    # por lo que nunca introduce informacion futura.
    session_open = pd.Series(open_.values, index=idx).groupby(date).transform("first")
    price_chg_from_open = close - session_open

    # --- Volumen acumulado de la sesion (cumsum causal dentro del dia) ---
    cum_vol = pd.Series(volume.values, index=idx).groupby(date).cumsum()

    # --- Mediana historica del volumen acumulado a la MISMA hora,
    #     usando exclusivamente las vol_n sesiones ANTERIORES (shift(1)
    #     sobre el eje de sesiones excluye la sesion actual por completo). ---
    tmp = pd.DataFrame({"date": date, "minute": minute, "cum_vol": cum_vol.values})
    pivot = tmp.pivot_table(
        index="date", columns="minute", values="cum_vol", aggfunc="last"
    ).sort_index()
    hist_median = pivot.rolling(
        window=vol_n, min_periods=max(2, vol_n // 2)
    ).median().shift(1)  # shift(1) de SESIONES -> solo sesiones pasadas completas

    long_df = hist_median.reset_index().melt(
        id_vars="date", var_name="minute", value_name="vol_hist_median"
    )
    long_df["minute"] = long_df["minute"].astype(int)
    merged = tmp.merge(long_df, on=["date", "minute"], how="left")
    vol_hist_median = pd.Series(merged["vol_hist_median"].values, index=idx)

    vol_ratio = cum_vol / vol_hist_median
    ret_threshold = -ret_umbral * atr
    vol_threshold = vol_mult * vol_hist_median
    hypothetical_stop_level = close - ret_stop * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "price_chg_from_open": price_chg_from_open,
            "cum_vol": cum_vol,
            "vol_hist_median": vol_hist_median,
            "vol_ratio": vol_ratio,
            "ret_threshold": ret_threshold,
            "vol_threshold": vol_threshold,
            "hypothetical_stop_level": hypothetical_stop_level,
            "minute": pd.Series(minute, index=idx),
        },
        index=idx,
    )
    return out


def generate_signals(df, ret_umbral, atr_n, vol_mult, vol_n, ret_stop):
    ind = indicators(df, ret_umbral, atr_n, vol_mult, vol_n, ret_stop)
    idx = df.index
    date = idx.normalize()
    minute = ind["minute"]

    is_entry_bar = minute == _ENTRY_MIN
    is_exit_bar = minute == _EXIT_MIN

    cond_ret = ind["price_chg_from_open"] < ind["ret_threshold"]
    cond_vol = ind["cum_vol"] > ind["vol_threshold"]
    valid = ind["atr"].notna() & ind["vol_hist_median"].notna()

    entries = (is_entry_bar & cond_ret & cond_vol & valid).fillna(False)

    # Nivel de stop fijado en la barra de entrada, propagado hacia adelante
    # SOLO dentro del mismo dia (groupby por fecha reinicia cada sesion),
    # por lo que nunca usa informacion de sesiones futuras.
    entry_price = df["close"].where(entries)
    entry_atr = ind["atr"].where(entries)

    entry_price_ff = entry_price.groupby(date).ffill()
    entry_atr_ff = entry_atr.groupby(date).ffill()

    stop_level = entry_price_ff - ret_stop * entry_atr_ff

    early_stop = (
        (df["low"] <= stop_level)
        & stop_level.notna()
        & (minute > _ENTRY_MIN)
        & (minute <= _EXIT_MIN)
    ).fillna(False)

    exits = (is_exit_bar | early_stop).fillna(False)

    return entries.astype(bool), exits.astype(bool)