import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_cierre": (1, 5, "int"),
    "umbral_caida": (0.2, 1.5, "float"),
    "atr_len": (10, 40, "int"),
    "tp_atr": (0.2, 1.0, "float"),
}


def _daily_atr_prev(df, atr_len, day_key):
    """ATR diario conocido al INICIO de cada sesión (solo usa días anteriores)."""
    daily = df.groupby(day_key).agg(
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    prev_close = daily["close"].shift(1)
    tr1 = daily["high"] - daily["low"]
    tr2 = (daily["high"] - prev_close).abs()
    tr3 = (daily["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_daily = tr.rolling(atr_len, min_periods=atr_len).mean()
    # shift(1): el ATR de "hoy" solo queda disponible una vez cerrado el día,
    # por lo que la sesión en curso solo puede usar el ATR hasta ayer.
    atr_daily_prev = atr_daily.shift(1)
    return atr_daily_prev


def indicators(df, barras_cierre, umbral_caida, atr_len, tp_atr):
    idx = df.index
    day_key = idx.normalize()

    # Hora del día de cada barra (entero, no depende de freq del índice).
    hour = pd.Series(idx.hour, index=idx)
    session_last_hour = int(hour.max())
    bars_to_close = (session_last_hour - hour).astype(float)

    # Retorno acumulado de la sesión en curso hasta la barra actual (cerrada).
    open_of_day = df.groupby(day_key)["open"].transform("first")
    cum_return = df["close"] / open_of_day - 1.0

    # Posición del cierre dentro del rango propio de la barra (0 = low, 1 = high).
    bar_range = df["high"] - df["low"]
    range_pos = (df["close"] - df["low"]) / bar_range.replace(0.0, np.nan)
    range_pos = range_pos.fillna(0.5)

    # ATR diario, disponible solo con información de días previos.
    atr_daily_prev = _daily_atr_prev(df, atr_len, day_key)
    day_key_series = pd.Series(day_key, index=idx)
    atr_prev = day_key_series.map(atr_daily_prev)

    out = pd.DataFrame(
        {
            "cum_return": cum_return,
            "range_pos": range_pos,
            "bars_to_close": bars_to_close,
            "atr_prev": atr_prev,
        },
        index=idx,
    )
    return out


def generate_signals(df, barras_cierre, umbral_caida, atr_len, tp_atr):
    ind = indicators(df, barras_cierre, umbral_caida, atr_len, tp_atr)

    cum_return = ind["cum_return"]
    range_pos = ind["range_pos"]
    bars_to_close = ind["bars_to_close"]
    atr_prev = ind["atr_prev"]

    cond_window = bars_to_close == barras_cierre
    cond_drop = cum_return < (-umbral_caida * atr_prev)
    cond_bottom = range_pos <= (1.0 / 3.0)

    entries = (cond_window & cond_drop & cond_bottom).fillna(False)
    entries = entries.astype(bool)

    # Precio de entrada vigente (forward-fill puro, sin información futura):
    # se "congela" el close de la barra de entrada hasta la próxima entrada.
    entry_price = df["close"].where(entries)
    entry_price_ffill = entry_price.ffill()

    is_last_bar = bars_to_close == 0.0
    tp_level = entry_price_ffill + tp_atr * atr_prev
    tp_hit = df["close"] >= tp_level

    has_open_ref = entry_price_ffill.notna()
    exits = (is_last_bar | tp_hit.fillna(False)) & has_open_ref
    exits = exits.fillna(False).astype(bool)

    return entries, exits