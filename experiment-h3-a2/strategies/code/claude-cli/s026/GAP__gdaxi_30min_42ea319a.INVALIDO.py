import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.001, 0.015, "float"),
    "gap_extra": (0.003, 0.03, "float"),
    "trend_len": (8, 60, "int"),
    "fill_frac": (0.2, 0.9, "float"),
}


def indicators(df, gap_min, gap_extra, trend_len, fill_frac):
    close = df["close"]
    open_ = df["open"]
    idx = df.index

    # Día calendario de cada barra, para localizar la primera barra de cada sesión
    day_id = pd.Series(idx.date, index=idx)
    is_first_bar = day_id.ne(day_id.shift(1))

    # Hueco de apertura respecto del cierre de la barra anterior (== cierre de
    # la sesión previa cuando la barra actual es la primera del día)
    prev_close = close.shift(1)
    gap = open_ / prev_close - 1.0

    # gap_max se construye a partir de gap_min + gap_extra (ambos > 0), de modo
    # que gap_max > gap_min SIEMPRE, sin importar los valores muestreados.
    gap_max = gap_min + gap_extra

    # Filtro de tendencia: media móvil de cierres, usando solo datos hasta la
    # barra actual (rolling estándar, sin center=True)
    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()

    # Precio objetivo de relleno parcial del hueco, fijado en la primera barra
    # del día y propagado hacia adelante (ffill solo usa información pasada)
    raw_target = open_ + fill_frac * (prev_close - open_)
    target_price = raw_target.where(is_first_bar).ffill()

    # Hora límite de la sesión europea: apertura del día + duración fija de la
    # sesión (Xetra ~09:00-17:30 => 8.5h). Se calcula a partir de la marca de
    # tiempo de la propia primera barra del día, propagada con ffill: no usa
    # ninguna barra futura, solo el instante de apertura ya conocido.
    session_hours = 8.5
    first_bar_ts = pd.Series(idx, index=idx).where(is_first_bar).ffill()
    session_close_ts = first_bar_ts + pd.Timedelta(hours=session_hours)

    out = pd.DataFrame(index=idx)
    out["gap"] = gap
    out["gap_min"] = gap_min
    out["gap_max"] = gap_max
    out["sma_trend"] = sma_trend
    out["target_price"] = target_price
    out["is_first_bar"] = is_first_bar
    out["session_close_ts"] = session_close_ts
    return out


def generate_signals(df, gap_min, gap_extra, trend_len, fill_frac):
    ind = indicators(df, gap_min, gap_extra, trend_len, fill_frac)
    close = df["close"]
    idx = df.index

    gap = ind["gap"]
    gap_max = gap_min + gap_extra

    # Hueco bajista de magnitud moderada: ni demasiado pequeño ni extremo.
    # Como gap_max > gap_min por construcción, el intervalo nunca es vacío.
    gap_ok = (gap < -gap_min) & (gap > -gap_max)

    # Contexto de tendencia alcista de fondo
    trend_ok = close > ind["sma_trend"]

    entries = ind["is_first_bar"] & gap_ok & trend_ok
    entries = entries.fillna(False)

    reached_target = close >= ind["target_price"]
    session_over = pd.Series(idx, index=idx) >= ind["session_close_ts"]

    exits = reached_target | session_over
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)