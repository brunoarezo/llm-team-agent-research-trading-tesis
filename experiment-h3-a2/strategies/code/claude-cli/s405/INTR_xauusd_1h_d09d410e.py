import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 5, "int"),
    "franja_horas": (2, 6, "int"),
    "ma_filtro": (8, 60, "int"),
    "hold_bars": (3, 12, "int"),
}


def _prev_day_return_negative(df):
    """Para cada barra, indica si el cierre diario de la jornada previa fue
    inferior al cierre de dos jornadas antes, usando solo información ya
    cerrada (cierre diario de ayer y antier)."""
    daily_close = df["close"].resample("1D").last()
    daily_close = daily_close.dropna()
    prev_close = daily_close.shift(1)
    prev2_close = daily_close.shift(2)
    prev_day_negative_daily = (prev_close < prev2_close).astype(float)

    # Mapear al índice horario: el valor vigente en cada barra horaria es el
    # de la última jornada diaria ya CERRADA antes de esa barra. Para ello
    # desplazamos el índice diario un día hacia delante (el dato de "ayer"
    # queda disponible a partir de "hoy") y reindexamos con forward-fill.
    shifted_index = prev_day_negative_daily.index + pd.Timedelta(days=1)
    availability = pd.Series(prev_day_negative_daily.values, index=shifted_index)
    availability = availability.sort_index()

    aligned = availability.reindex(df.index.normalize(), method="ffill")
    aligned.index = df.index
    return aligned.fillna(0).astype(bool)


def indicators(df, hora_inicio, franja_horas, ma_filtro, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    hour = df.index.hour
    hora_fin = (hora_inicio + franja_horas) % 24
    if hora_fin > hora_inicio:
        en_franja = (hour >= hora_inicio) & (hour < hora_fin)
    else:
        en_franja = (hour >= hora_inicio) | (hour < hora_fin)
    en_franja = pd.Series(en_franja, index=df.index)

    sesion_previa_debil = _prev_day_return_negative(df)

    # Primera barra de la franja dentro de cada día: marca el inicio real de
    # la ventana horaria para evitar entrar en cada barra de la franja.
    es_primera_barra_franja = en_franja & (~en_franja.shift(1).fillna(False))

    debajo_ma = close < ma

    out = pd.DataFrame(index=df.index)
    out["ma_filtro"] = ma
    out["en_franja"] = en_franja.astype(float)
    out["es_primera_barra_franja"] = es_primera_barra_franja.astype(float)
    out["sesion_previa_debil"] = sesion_previa_debil.astype(float)
    out["debajo_ma"] = debajo_ma.astype(float)
    out["close_menos_ma"] = close - ma
    return out


def generate_signals(df, hora_inicio, franja_horas, ma_filtro, hold_bars):
    ind = indicators(df, hora_inicio, franja_horas, ma_filtro, hold_bars)

    entries = (
        (ind["es_primera_barra_franja"] > 0)
        & (ind["sesion_previa_debil"] > 0)
        & (ind["debajo_ma"] > 0)
    )
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.values)
    n = len(df)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits