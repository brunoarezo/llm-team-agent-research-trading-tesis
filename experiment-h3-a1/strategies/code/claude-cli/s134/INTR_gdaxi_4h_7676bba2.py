import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_mult": (0.5, 3.0, "float"),
    "regime_n": (5, 60, "int"),
    "hold_bars": (1, 12, "int"),
    "vol_lookback": (10, 40, "int"),
}


def _monday_snapshot_features(df, regime_n, vol_lookback):
    """
    Construye, a partir de las barras de 4h, una serie diaria (solo días de
    negociación) y luego "congela" los valores del lunes de cada semana,
    propagándolos hacia adelante (ffill) y desplazándolos un día completo
    para que solo estén disponibles a partir del primer bar posterior al
    lunes (es decir, el martes). Así se evita cualquier fuga de información
    intradía del propio lunes o de días futuros.
    """
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    daily = daily.dropna(how="all")

    daily_ret = daily["close"].pct_change()
    daily_vol_std = daily_ret.rolling(vol_lookback).std()
    daily_ma = daily["close"].rolling(regime_n).mean()

    dow = daily.index.dayofweek
    is_monday = dow == 0

    mon_ret = daily_ret.where(is_monday).ffill()
    mon_high = daily["high"].where(is_monday).ffill()
    mon_close = daily["close"].where(is_monday).ffill()
    mon_vol_std = daily_vol_std.where(is_monday).ffill()
    mon_ma = daily_ma.where(is_monday).ffill()

    # Desplazamos un día completo: el valor calculado "en" el lunes solo
    # queda disponible a partir del día siguiente (el martes).
    mon_ret = mon_ret.shift(1)
    mon_high = mon_high.shift(1)
    mon_close = mon_close.shift(1)
    mon_vol_std = mon_vol_std.shift(1)
    mon_ma = mon_ma.shift(1)

    daily_features = pd.DataFrame(
        {
            "monday_return": mon_ret,
            "monday_high": mon_high,
            "monday_close": mon_close,
            "monday_vol_std": mon_vol_std,
            "regime_ma": mon_ma,
        }
    )

    date_key = df.index.normalize()
    features = daily_features.reindex(date_key)
    features.index = df.index
    return features


def indicators(df, down_mult, regime_n, hold_bars, vol_lookback):
    feat = _monday_snapshot_features(df, regime_n, vol_lookback)

    out = pd.DataFrame(index=df.index)
    out["monday_return"] = feat["monday_return"]
    out["monday_vol_std"] = feat["monday_vol_std"]
    out["return_threshold"] = down_mult * feat["monday_vol_std"]
    out["monday_close"] = feat["monday_close"]
    out["regime_ma"] = feat["regime_ma"]
    out["monday_high"] = feat["monday_high"]
    # hold_bars no genera un indicador continuo propio (solo desplaza la
    # salida temporal), se deja constante para que quede documentado.
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, down_mult, regime_n, hold_bars, vol_lookback):
    ind = indicators(df, down_mult, regime_n, hold_bars, vol_lookback)

    date_key = pd.Series(df.index.normalize(), index=df.index)
    is_new_day = date_key.ne(date_key.shift(1))
    is_tuesday = pd.Series(df.index.dayofweek == 1, index=df.index)

    valid = (
        ind["monday_return"].notna()
        & ind["monday_vol_std"].notna()
        & ind["regime_ma"].notna()
        & ind["monday_close"].notna()
    )

    cond_down = ind["monday_return"] < 0
    cond_magnitude = ind["monday_return"].abs() > ind["return_threshold"]
    cond_regime = ind["monday_close"] > ind["regime_ma"]

    entries = is_tuesday & is_new_day & valid & cond_down & cond_magnitude & cond_regime
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de cada entrada. shift()
    # con periodo positivo solo mira hacia atrás, no hay adelanto de datos.
    exit_by_hold = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida anticipada: el precio cierra por encima del máximo del lunes
    # (valor ya materializado y disponible desde el martes en adelante).
    exit_by_high = (df["close"] > ind["monday_high"]) & ind["monday_high"].notna()

    exits = (exit_by_hold | exit_by_high).fillna(False).astype(bool)

    return entries, exits