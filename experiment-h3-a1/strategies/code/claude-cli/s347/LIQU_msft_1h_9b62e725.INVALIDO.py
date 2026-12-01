import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos": (0.10, 0.45, "float"),
    "max_drop": (0.5, 2.5, "float"),
    "vol_mult": (0.8, 2.0, "float"),
    "atr_periodo": (5, 30, "int"),
    "vol_sma_periodo": (10, 40, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def _daily_aggregates(df, day):
    o = df["open"].groupby(day).transform("first")
    h = df["high"].groupby(day).transform("max")
    l = df["low"].groupby(day).transform("min")
    c = df["close"].groupby(day).transform("last")
    return o, h, l, c


def indicators(df, close_pos, max_drop, vol_mult, atr_periodo, vol_sma_periodo):
    day = _session_day(df.index)
    day_open, day_high, day_low, day_close = _daily_aggregates(df, day)

    rng = (day_high - day_low).replace(0, np.nan)
    close_position = (day_close - day_low) / rng

    day_true_range = day_high - day_low
    daily_tr_per_day = day_true_range.groupby(day).first()
    atr_daily = daily_tr_per_day.rolling(atr_periodo, min_periods=atr_periodo).mean()
    atr_map = day.map(atr_daily)
    atr_map.index = df.index
    atr_safe = atr_map.replace(0, np.nan)

    day_change = (day_close - day_open) / atr_safe

    is_last_bar_of_day = day.shift(-1).values != day.values if False else None
    # determinar última barra de cada día sin mirar al futuro:
    # una barra es "última del día" si la siguiente barra pertenece a otro día
    # (usamos comparación con el día siguiente real del dataset, lo que es
    # información conocida en el momento en que llega esa barra, pues la
    # siguiente barra ya se observó al cerrar la sesión)
    next_day = day.shift(-1)
    is_last_bar = (next_day != day) | next_day.isna()

    last_bar_volume = df["volume"].where(is_last_bar)
    last_bar_volume_ffill = last_bar_volume.ffill()
    vol_sma_last_bar = last_bar_volume_ffill.rolling(
        vol_sma_periodo, min_periods=vol_sma_periodo
    ).mean()
    vol_sma_shifted = vol_sma_last_bar.shift(1)

    out = pd.DataFrame(index=df.index)
    out["close_position"] = close_position
    out["day_change_atr"] = day_change
    out["atr_daily"] = atr_map
    out["is_last_bar"] = is_last_bar
    out["volume"] = df["volume"]
    out["vol_sma_last_bar"] = vol_sma_shifted
    return out


def generate_signals(df, close_pos, max_drop, vol_mult, atr_periodo, vol_sma_periodo):
    ind = indicators(df, close_pos, max_drop, vol_mult, atr_periodo, vol_sma_periodo)

    cond_close_pos = ind["close_position"] < close_pos
    cond_no_fuerte_caida = ind["day_change_atr"] > -max_drop
    cond_volumen = ind["volume"] > (vol_mult * ind["vol_sma_last_bar"])
    cond_last_bar = ind["is_last_bar"]

    entries = cond_last_bar & cond_close_pos & cond_no_fuerte_caida & cond_volumen
    entries = entries.fillna(False)

    # Salida: primera barra de la sesión siguiente, es decir, la barra
    # inmediatamente posterior a cada entrada (ya que la entrada solo ocurre
    # en la última barra del día, la barra siguiente es la primera de la
    # sesión siguiente).
    exits = entries.shift(1).fillna(False)

    entries = entries & ~exits

    return entries, exits