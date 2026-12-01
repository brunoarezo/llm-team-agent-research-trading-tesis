import pandas as pd
import numpy as np

PARAM_SPACE = {
    "displacement_k": (0.15, 1.2, "float"),
    "atr_lb": (5, 30, "int"),
    "stop_k": (0.15, 1.5, "float"),
}


def _daily_frame(df):
    # Clave de día como Timestamp normalizado (medianoche). Se usa solo como
    # grouper y para hacer .map(), nunca para hacer shift sobre un objeto
    # groupby (eso es lo que dispara NullFrequencyError con datos horarios
    # que no tienen freq fija por los huecos de fin de semana).
    day = pd.Series(df.index.normalize(), index=df.index)
    grouped = df.groupby(day)
    daily_open = grouped["open"].first()
    daily_high = grouped["high"].max()
    daily_low = grouped["low"].min()
    daily_close = grouped["close"].last()
    return day, daily_open, daily_high, daily_low, daily_close


def _daily_atr_available(daily_high, daily_low, daily_close, atr_lb):
    # Todas las operaciones de shift/rolling se aplican sobre Series planas
    # (no sobre un objeto groupby), con shift posicional puro (sin freq=),
    # por lo que nunca requieren que el índice tenga una frecuencia fija.
    prev_close = daily_close.shift(1)
    tr = np.maximum(
        daily_high - daily_low,
        np.maximum((daily_high - prev_close).abs(), (daily_low - prev_close).abs()),
    )
    atr = tr.rolling(atr_lb, min_periods=atr_lb).mean()
    # Disponible recién al cierre del día anterior: se retrasa un día entero.
    return atr.shift(1)


def indicators(df, displacement_k, atr_lb, stop_k):
    day, daily_open, daily_high, daily_low, daily_close = _daily_frame(df)
    atr_available = _daily_atr_available(daily_high, daily_low, daily_close, atr_lb)

    ref_price = day.map(daily_open)
    atr = day.map(atr_available)

    upper_band = ref_price + displacement_k * atr
    lower_band = ref_price - stop_k * atr

    out = pd.DataFrame(index=df.index)
    out["ref_price"] = ref_price
    out["atr"] = atr
    out["upper_band"] = upper_band
    out["lower_band"] = lower_band
    out["displacement"] = df["close"] - ref_price
    return out


def generate_signals(df, displacement_k, atr_lb, stop_k):
    ind = indicators(df, displacement_k, atr_lb, stop_k)
    day = pd.Series(df.index.normalize(), index=df.index)

    close = df["close"]
    valid = ind["atr"].notna() & ind["ref_price"].notna()

    breakout = valid & (close > ind["upper_band"])
    # Una sola entrada por día: solo cuenta el primer disparo de ruptura.
    breakout_count_today = breakout.groupby(day).cumsum()
    entries = breakout & (breakout_count_today == 1)
    entries = entries.fillna(False)

    stop_hit = valid & (close < ind["lower_band"])

    # Última barra del día: estructura de calendario (hora de cierre de
    # sesión), no información futura de precio. Se obtiene con un
    # groupby().transform('max') sobre el propio índice, sin usar shift(-1).
    ts = pd.Series(df.index, index=df.index)
    last_ts_of_day = ts.groupby(day).transform("max")
    is_last_bar_of_day = ts == last_ts_of_day

    exits = (stop_hit | is_last_bar_of_day).fillna(False)

    return entries.astype(bool), exits.astype(bool)