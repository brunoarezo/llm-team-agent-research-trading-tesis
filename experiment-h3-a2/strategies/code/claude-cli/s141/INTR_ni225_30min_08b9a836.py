import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (1, 6, "int"),
    "rango_max_atr": (0.1, 1.0, "float"),
    "hold_max": (2, 20, "int"),
    "atr_period": (7, 21, "int"),
}


def _session_day(df):
    # Clave de sesión: fecha normalizada del índice intradía.
    return df.index.normalize()


def _opening_range(df, or_bars, day):
    # Numero de barra dentro de la sesión (0 = primera barra tras la apertura).
    row_num = df.groupby(day).cumcount()

    # Solo se usan las primeras `or_bars` barras de cada sesión para construir
    # el rango. cummax/cummin son causales (solo miran hacia atrás dentro del
    # grupo); fuera de la ventana se enmascara con NaN y luego se propaga hacia
    # adelante (ffill, causal) el último valor ya conocido, de modo que el
    # rango queda "congelado" una vez completado, sin usar barras futuras.
    in_window = row_num < or_bars
    high_w = df["high"].where(in_window)
    low_w = df["low"].where(in_window)

    or_high = high_w.groupby(day).cummax()
    or_low = low_w.groupby(day).cummin()

    or_high = or_high.groupby(day).ffill()
    or_low = or_low.groupby(day).ffill()

    return row_num, or_high, or_low


def _daily_atr(df, atr_period, day):
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(how="all")

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # Se usa el ATR calculado hasta el cierre del día ANTERIOR: es la
    # información disponible antes de que abra la sesión de hoy, evitando
    # cualquier adelanto de información intradía.
    atr_prev_day = atr.shift(1)

    atr_prev = atr_prev_day.reindex(day)
    atr_prev.index = df.index
    return atr_prev


def indicators(df, or_bars, rango_max_atr, hold_max, atr_period):
    day = _session_day(df)

    row_num, or_high, or_low = _opening_range(df, or_bars, day)
    or_range = or_high - or_low
    atr_prev = _daily_atr(df, atr_period, day)

    range_ratio = or_range / atr_prev

    out = pd.DataFrame(
        {
            "row_num": row_num.astype(float),
            "or_high": or_high,
            "or_low": or_low,
            "or_range": or_range,
            "atr_prev": atr_prev,
            "range_ratio": range_ratio,
            "rango_max_atr": float(rango_max_atr),
            "hold_max": float(hold_max),
        },
        index=df.index,
    )
    return out


def generate_signals(df, or_bars, rango_max_atr, hold_max, atr_period):
    day = _session_day(df)
    ind = indicators(df, or_bars, rango_max_atr, hold_max, atr_period)

    row_num = ind["row_num"]
    or_high = ind["or_high"]
    or_low = ind["or_low"]
    or_range = ind["or_range"]
    atr_prev = ind["atr_prev"]

    # Rango de apertura estrecho respecto al ATR diario: menos movimiento ya
    # consumido durante la formación del rango.
    narrow_range = or_range.notna() & atr_prev.notna() & (or_range < rango_max_atr * atr_prev)

    # Ruptura: barra POSTERIOR a la ventana de apertura (row_num >= or_bars)
    # que cierra por encima del máximo del rango.
    breakout_cond = (row_num >= or_bars) & or_high.notna() & (df["close"] > or_high) & narrow_range
    breakout_cond = breakout_cond.fillna(False)

    # Solo una entrada por sesión: se queda con la primera ocurrencia del día.
    breakout_seq = breakout_cond.groupby(day).cumsum()
    entries = breakout_cond & (breakout_seq == 1)

    # Marca causal de "en posición" dentro de la sesión (0 antes de entrar,
    # 1 desde la barra de entrada en adelante); como solo hay una entrada por
    # sesión, el cumsum de `entries` ya es 0/1.
    in_pos_flag = entries.groupby(day).cumsum()
    bars_since_entry = in_pos_flag.groupby(day).cumsum() - 1
    in_pos_bool = in_pos_flag.astype(bool)

    # Stop estructural: cierre por debajo del mínimo del rango de apertura.
    stop_exit = in_pos_bool & (df["close"] < or_low)

    # Límite de barras en la operación.
    hold_exit = in_pos_bool & (bars_since_entry >= hold_max)

    # Salvaguarda de cierre de sesión: si la posición seguía abierta en la
    # última barra de la sesión anterior, se cierra en cuanto empieza la
    # sesión siguiente (uso de shift(1), solo pasado, no de shift(-1)).
    new_session_start = day != day.to_series(index=df.index).shift(1)
    was_in_pos_prev_bar = in_pos_flag.shift(1).fillna(0).astype(bool)
    session_close_exit = new_session_start & was_in_pos_prev_bar

    exits = (stop_exit | hold_exit | session_close_exit).fillna(False)
    entries = entries.fillna(False)

    return entries.astype(bool), exits.astype(bool)