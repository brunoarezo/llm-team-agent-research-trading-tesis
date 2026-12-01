import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_corte_dec": (9.5, 11.25, "float"),
    "hora_salida_dec": (14.0, 15.25, "float"),
    "ret_min": (0.05, 2.0, "float"),
    "atr_period": (5, 30, "int"),
    "umbral_tercio": (0.4, 0.9, "float"),
}


def _hour_dec(df):
    idx = df.index
    return pd.Series(idx.hour + idx.minute / 60.0, index=idx)


def indicators(df, hora_corte_dec, hora_salida_dec, ret_min, atr_period, umbral_tercio):
    date = df.index.normalize()
    hour_dec = _hour_dec(df)

    session_open = df.groupby(date)["open"].transform("first")

    # ATR estándar (causal: usa cierre previo, sin datos futuros)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_frac = atr / df["close"]

    # Bandera de tramo matinal (antes/después del corte) y detección causal
    # de la barra de corte: la primera barra "después del corte" mira, con
    # shift(1) (pasado), a la barra anterior del mismo día, que es la última
    # barra del tramo matinal. No se usa shift(-n) en ningún momento.
    is_after_cutoff = hour_dec > hora_corte_dec
    prev_after_cutoff = is_after_cutoff.groupby(date).shift(1).fillna(False).astype(bool)
    trigger_bar = is_after_cutoff & (~prev_after_cutoff)

    running_high_max = df["high"].groupby(date).cummax()
    running_low_min = df["low"].groupby(date).cummin()

    cutoff_close = df["close"].groupby(date).shift(1)
    tramo_max = running_high_max.groupby(date).shift(1)
    tramo_min = running_low_min.groupby(date).shift(1)
    atr_frac_cutoff = atr_frac.groupby(date).shift(1)

    corte_ret = cutoff_close / session_open - 1.0
    range_den = (tramo_max - tramo_min).replace(0.0, np.nan)
    position_in_range = (cutoff_close - tramo_min) / range_den

    # Barra de salida por hora fija: primera barra del día cuya hora >= hora_salida_dec
    is_ge_salida = hour_dec >= hora_salida_dec
    prev_ge_salida = is_ge_salida.groupby(date).shift(1).fillna(False).astype(bool)
    salida_bar = is_ge_salida & (~prev_ge_salida)

    # Mínimo del tramo matinal propagado hacia adelante desde la barra de
    # disparo (solo usa el valor ya conocido en esa barra, sin mirar futuro)
    tramo_min_active = tramo_min.where(trigger_bar).groupby(date).ffill()

    out = pd.DataFrame(index=df.index)
    out["hour_dec"] = hour_dec
    out["session_open"] = session_open
    out["cutoff_close"] = cutoff_close
    out["tramo_max"] = tramo_max
    out["tramo_min"] = tramo_min
    out["corte_ret"] = corte_ret
    out["atr_frac_cutoff"] = atr_frac_cutoff
    out["ret_threshold"] = ret_min * atr_frac_cutoff
    out["position_in_range"] = position_in_range
    out["trigger_bar"] = trigger_bar
    out["salida_bar"] = salida_bar
    out["tramo_min_active"] = tramo_min_active
    return out


def generate_signals(df, hora_corte_dec, hora_salida_dec, ret_min, atr_period, umbral_tercio):
    ind = indicators(
        df,
        hora_corte_dec=hora_corte_dec,
        hora_salida_dec=hora_salida_dec,
        ret_min=ret_min,
        atr_period=atr_period,
        umbral_tercio=umbral_tercio,
    )

    entry_cond = (
        ind["trigger_bar"]
        & ind["corte_ret"].notna()
        & ind["ret_threshold"].notna()
        & ind["position_in_range"].notna()
        & (ind["corte_ret"] > ind["ret_threshold"])
        & (ind["position_in_range"] >= umbral_tercio)
    )
    entries = entry_cond.fillna(False)

    stop_cond = (df["close"] < ind["tramo_min_active"]).fillna(False)
    exits = (ind["salida_bar"].fillna(False) | stop_cond)

    return entries, exits