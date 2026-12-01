import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 12, "int"),
    "hora_salida": (12, 18, "int"),
    "umbral_ret": (0.1, 1.5, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (2, 8, "int"),
}


def _daily_building_blocks(df, n_atr):
    """Agregados diarios causales: para cada día D usan solo barras de D
    (todas anteriores o iguales a cualquier barra futura), y luego se
    desplazan un día (shift(1), nunca shift(-n)) para que el valor quede
    disponible recién en el día siguiente, cuando ya está completamente
    cerrado."""
    daily_close = df["close"].resample("D").last().dropna()
    daily_high = df["high"].resample("D").max().reindex(daily_close.index)
    daily_low = df["low"].resample("D").min().reindex(daily_close.index)

    # Ancla de sesión americana: primer cierre disponible a partir de las 14:00 UTC.
    mask_us = df.index.hour >= 14
    us_start_close = (
        df["close"].where(mask_us).resample("D").first().reindex(daily_close.index)
    )

    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(n_atr, min_periods=n_atr).mean()

    # Movimiento (en puntos, no en % -> mismas unidades que el ATR) durante
    # el tramo americano de ese mismo día.
    us_move_daily = daily_close - us_start_close

    # Se desplazan un día: el valor que "ve" el día D corresponde al día D-1,
    # ya cerrado por completo.
    atr_prev_daily = atr_daily.shift(1)
    us_move_prev_daily = us_move_daily.shift(1)

    return atr_prev_daily, us_move_prev_daily


def indicators(df, hora_entrada, hora_salida, umbral_ret, n_atr, hold_bars):
    atr_prev_daily, us_move_prev_daily = _daily_building_blocks(df, n_atr)

    date_key = df.index.normalize()
    atr_prev = pd.Series(
        atr_prev_daily.reindex(date_key).values, index=df.index, name="atr_prev"
    )
    us_move_prev = pd.Series(
        us_move_prev_daily.reindex(date_key).values,
        index=df.index,
        name="us_move_prev",
    )
    ratio = (us_move_prev / atr_prev).rename("ratio")

    out = pd.DataFrame(
        {
            "us_move_prev": us_move_prev,
            "atr_prev": atr_prev,
            "ratio": ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_ret, n_atr, hold_bars):
    ind = indicators(df, hora_entrada, hora_salida, umbral_ret, n_atr, hold_bars)

    hour = df.index.hour
    mask_entry_hour = hour == hora_entrada
    mask_exit_hour = hour == hora_salida

    # Cierre americano ya elaborado (barras cerradas) por encima de
    # umbral_ret * ATR(n_atr) del día anterior -> ambos en las mismas
    # unidades (puntos), ratio adimensional.
    strong_us_close = ind["ratio"] > umbral_ret

    entries = (mask_entry_hour & strong_us_close).fillna(False).astype(bool)

    # Salida por hora objetivo, o por límite de barras desde la última
    # entrada si esa hora no aparece ese día (p.ej. sesión reducida).
    entry_id = entries.cumsum()
    bars_since_entry = entries.groupby(entry_id).cumcount()
    hold_exit = (entry_id > 0) & (bars_since_entry >= hold_bars)

    exits = (mask_exit_hour | hold_exit).fillna(False).astype(bool)

    return entries, exits