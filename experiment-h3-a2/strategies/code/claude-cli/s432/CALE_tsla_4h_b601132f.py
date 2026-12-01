import numpy as np
import pandas as pd

PARAM_SPACE = {
    "pos_rango": (0.1, 0.9, "float"),
    "atr_len": (10, 80, "int"),
    "max_rango_atr": (1.0, 8.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, pos_rango, atr_len, max_rango_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- Rango acumulado de la semana en curso (causal: cummax/cummin
    # dentro de cada semana, usando solo barras ya vistas) ---
    week_id = df.index.to_period("W-SUN")  # semana lunes-domingo
    grp_high = high.groupby(week_id)
    grp_low = low.groupby(week_id)
    cum_high = grp_high.cummax()
    cum_low = grp_low.cummin()
    week_range = cum_high - cum_low

    pos_en_rango = (close - cum_low) / week_range.replace(0, np.nan)

    # --- ATR causal (media móvil del rango verdadero) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    rango_en_atr = week_range / atr.replace(0, np.nan)

    weekday = pd.Series(df.index.weekday, index=df.index)

    # Primera barra de 4h del viernes: la que sigue inmediatamente a la
    # última barra del jueves (solo mira hacia atrás con shift(1)).
    es_primera_barra_viernes = (weekday == 4) & (weekday.shift(1) == 3)

    out = pd.DataFrame(
        {
            "cum_high_semana": cum_high,
            "cum_low_semana": cum_low,
            "rango_semana": week_range,
            "pos_en_rango": pos_en_rango,
            "atr": atr,
            "rango_semana_en_atr": rango_en_atr,
            "weekday": weekday,
            "es_primera_barra_viernes": es_primera_barra_viernes.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, pos_rango, atr_len, max_rango_atr, hold_bars):
    ind = indicators(df, pos_rango, atr_len, max_rango_atr, hold_bars)

    # El estado "al cierre del jueves" es exactamente el valor de la barra
    # anterior cuando la barra actual es la primera de 4h del viernes
    # (jueves y viernes son sesiones consecutivas, sin barras intermedias).
    pos_jueves = ind["pos_en_rango"].shift(1)
    rango_atr_jueves = ind["rango_semana_en_atr"].shift(1)
    es_primera_viernes = ind["es_primera_barra_viernes"] > 0.5

    entries = (
        es_primera_viernes
        & (pos_jueves <= pos_rango)
        & (rango_atr_jueves <= max_rango_atr)
        & (rango_atr_jueves > 0)
    )
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras de 4h después de la entrada
    # (aproxima el cierre del viernes / ventana de vencimiento, con
    # cierre forzado si la semana se acorta por festivo).
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits