import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes, día objetivo de recomposición
    "rango_mult": (0.6, 2.4, "float"), # rango contenido = rango_mult * ATR diario
    "atr_n": (5, 30, "int"),           # nº de sesiones diarias para el ATR
    "ma_n": (5, 30, "int"),            # nº de sesiones diarias para la media móvil
    "hold_bars": (1, 12, "int"),       # barras de 2h que se mantiene la posición
}


def _daily_context(df, atr_n, ma_n):
    """Agrega el 2h a sesiones diarias y calcula ATR/MA/rango diarios,
    todo desplazado un día para representar la última sesión COMPLETA y CERRADA."""
    daily = df.resample("1D").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    ).dropna(subset=["close"])

    daily_range = daily["high"] - daily["low"]

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    ma_daily = daily["close"].rolling(ma_n, min_periods=ma_n).mean()

    # Desplazamos un día: en la primera barra del día D solo conocemos
    # lo ocurrido hasta el cierre del día D-1.
    out = pd.DataFrame(
        {
            "prev_range": daily_range.shift(1),
            "prev_atr": atr_daily.shift(1),
            "prev_ma": ma_daily.shift(1),
            "prev_close": daily["close"].shift(1),
            "prev_low": daily["low"].shift(1),
        }
    )
    return out


def _map_daily_to_bars(df, daily_frame):
    """Traslada cada columna diaria (ya desplazada, por tanto causal) a
    todas las barras intradía de ese mismo día natural."""
    day_key = df.index.normalize()
    mapped = {}
    for col in daily_frame.columns:
        looked_up = daily_frame[col].reindex(day_key)
        mapped[col] = pd.Series(looked_up.values, index=df.index)
    return pd.DataFrame(mapped, index=df.index)


def indicators(df, dia_entrada, rango_mult, atr_n, ma_n, hold_bars):
    daily_ctx = _daily_context(df, atr_n, ma_n)
    bar_ctx = _map_daily_to_bars(df, daily_ctx)

    day_key = df.index.normalize()
    day_key_series = pd.Series(day_key, index=df.index)
    is_new_day = (day_key_series != day_key_series.shift(1)).astype(int)
    weekday_flag = (day_key.dayofweek == dia_entrada).astype(int)

    out = pd.DataFrame(index=df.index)
    out["prev_range"] = bar_ctx["prev_range"]
    out["prev_atr"] = bar_ctx["prev_atr"]
    out["prev_ma"] = bar_ctx["prev_ma"]
    out["prev_close"] = bar_ctx["prev_close"]
    out["prev_low"] = bar_ctx["prev_low"]
    out["rango_umbral"] = rango_mult * bar_ctx["prev_atr"]
    out["is_new_day"] = is_new_day
    out["is_target_weekday"] = weekday_flag
    out["first_bar_target_day"] = is_new_day * weekday_flag
    # hold_bars no altera indicadores continuos, solo la duración de la salida.
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, dia_entrada, rango_mult, atr_n, ma_n, hold_bars):
    ind = indicators(df, dia_entrada, rango_mult, atr_n, ma_n, hold_bars)

    first_bar_target = ind["first_bar_target_day"] > 0
    rango_contenido = ind["prev_range"] < (rango_mult * ind["prev_atr"])
    tendencia_favorable = ind["prev_close"] > ind["prev_ma"]

    entry_signal = (first_bar_target & rango_contenido & tendencia_favorable).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    entry_arr = entry_signal.to_numpy()
    prev_low_arr = ind["prev_low"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    stop_level = -np.inf

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                in_position = True
                bars_in_pos = 0
                stop_level = prev_low_arr[i] if not np.isnan(prev_low_arr[i]) else -np.inf
                entries_arr[i] = True
        else:
            bars_in_pos += 1
            hit_stop = close[i] < stop_level
            hit_time = bars_in_pos >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits