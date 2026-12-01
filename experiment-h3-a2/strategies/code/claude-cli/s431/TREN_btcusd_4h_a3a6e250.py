import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 150, "int"),
    "mom_len": (4, 40, "int"),
    "flat_bars": (1, 6, "int"),
    "hold_max": (6, 80, "int"),
}


def _weekend_window_mask(index: pd.DatetimeIndex, flat_bars: int) -> pd.Series:
    """
    Marca True en las barras que deben quedar planas por la ventana de
    cierre semanal: sábado y domingo completos, más las `flat_bars`
    últimas barras del viernes (aproximación por conteo de barras dentro
    del día, sin usar información futura).
    """
    dow = index.dayofweek  # 0=lunes ... 5=sábado, 6=domingo
    is_sat_sun = (dow == 5) | (dow == 6)

    is_friday = dow == 4
    # posición de la barra dentro del día (0,1,2,...) usando solo pasado/presente
    day_key = index.normalize()
    day_key_series = pd.Series(day_key, index=index)
    pos_in_day = day_key_series.groupby(day_key_series).cumcount()
    # tamaño total de barras de ese día, conocido una vez transcurrido el día;
    # para el viernes en curso usamos el conteo esperado de barras de 4h (6/día)
    bars_per_day = 6
    bars_from_end = bars_per_day - 1 - pos_in_day
    friday_closing = is_friday & (bars_from_end.values < flat_bars)

    return pd.Series(is_sat_sun | friday_closing, index=index)


def indicators(df, ma_len, mom_len, flat_bars, hold_max):
    close = df["close"]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()
    momentum = close.pct_change(periods=mom_len)

    weekend_block = _weekend_window_mask(df.index, flat_bars)

    dow = df.index.dayofweek
    is_business_day = (dow >= 0) & (dow <= 4)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["momentum"] = momentum
    out["close_above_ma"] = (close > ma).astype(float)
    out["weekend_block"] = weekend_block.astype(float)
    out["is_business_day"] = pd.Series(is_business_day, index=df.index).astype(float)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, ma_len, mom_len, flat_bars, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, ma_len, mom_len, flat_bars, hold_max)
    ma = ind["ma"]
    momentum = ind["momentum"]
    weekend_block = ind["weekend_block"].astype(bool)
    is_business_day = ind["is_business_day"].astype(bool)

    trend_up = close > ma
    mom_up = momentum > 0

    tradeable = is_business_day & (~weekend_block)

    raw_entry_cond = trend_up & mom_up & tradeable
    raw_exit_cond = (close < ma) | weekend_block

    valid = ma.notna() & momentum.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry_cond.values
    raw_exit_vals = raw_exit_cond.values
    valid_vals = valid.values

    for t in range(n):
        if not valid_vals[t]:
            # sin datos suficientes todavía, no se opera
            if in_position:
                bars_in_position += 1
                if bars_in_position >= hold_max:
                    exits.iloc[t] = True
                    in_position = False
                    bars_in_position = 0
            continue

        if in_position:
            bars_in_position += 1
            force_exit = raw_exit_vals[t] or (bars_in_position >= hold_max)
            if force_exit:
                exits.iloc[t] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_vals[t]:
                entries.iloc[t] = True
                in_position = True
                bars_in_position = 0

    return entries, exits