import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (10, 22, "int"),
    "atr_dias": (10, 40, "int"),
    "max_rango_rel": (0.5, 1.6, "float"),
    "ma_tendencia": (20, 150, "int"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, hora_cierre, atr_dias, max_rango_rel, ma_tendencia, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Fecha calendario de cada barra (para agrupar por día)
    fecha = pd.Series(df.index.date, index=df.index)

    # True range intradía acumulado dentro del día en curso, usando solo
    # barras ya cerradas hasta la actual (expanding max/min dentro del día)
    high_dia = high.groupby(fecha).cummax()
    low_dia = low.groupby(fecha).cummin()
    rango_dia_actual = high_dia - low_dia

    # ATR diario (true range clásico) calculado sobre barras diarias ya
    # cerradas (resample a día, usando solo información pasada completa).
    # Para no mezclar el día en curso (incompleto) en el ATR de referencia,
    # construimos el ATR diario con los OHLC diarios y luego lo propagamos
    # con shift(1) a nivel diario antes de reindexar a las barras horarias.
    df_diario = pd.DataFrame({
        "open": df["open"],
        "high": high,
        "low": low,
        "close": close,
    })
    diario = df_diario.groupby(fecha).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    cierre_prev_diario = diario["close"].shift(1)
    tr_diario = pd.concat([
        diario["high"] - diario["low"],
        (diario["high"] - cierre_prev_diario).abs(),
        (diario["low"] - cierre_prev_diario).abs(),
    ], axis=1).max(axis=1)
    atr_diario = tr_diario.rolling(atr_dias, min_periods=atr_dias).mean()
    # Desplazamos un día el ATR para que, al mapearlo a las barras del día
    # en curso, solo use información de días anteriores ya cerrados.
    atr_diario_prev = atr_diario.shift(1)

    # Mapear el ATR (de días anteriores) a cada barra horaria según su fecha
    fecha_a_atr = atr_diario_prev.to_dict()
    atr_ref = fecha.map(fecha_a_atr)
    atr_ref.index = df.index

    rango_rel = rango_dia_actual / atr_ref

    ma_tend = close.rolling(ma_tendencia, min_periods=ma_tendencia).mean()

    # Hora de cada barra
    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rango_dia_actual"] = rango_dia_actual
    out["atr_referencia"] = atr_ref
    out["rango_rel"] = rango_rel
    out["ma_tendencia"] = ma_tend
    out["hora"] = hora
    out["es_hora_cierre"] = (hora == hora_cierre).astype(int)
    return out


def generate_signals(df, hora_cierre, atr_dias, max_rango_rel, ma_tendencia, hold_bars):
    ind = indicators(df, hora_cierre, atr_dias, max_rango_rel, ma_tendencia, hold_bars)
    close = df["close"]

    es_cierre = ind["hora"] == hora_cierre
    rango_ok = ind["rango_rel"] < max_rango_rel
    tendencia_ok = close > ind["ma_tendencia"]

    entries_raw = es_cierre & rango_ok & tendencia_ok
    entries_raw = entries_raw.fillna(False)

    # La salida ocurre hold_bars barras después de la entrada (apertura
    # de la sesión siguiente, asumiendo hold_bars barras de distancia).
    entries = entries_raw.copy()
    exits = entries_raw.shift(hold_bars).fillna(False)

    # Evitar que una entrada y una salida coincidan exactamente en la misma
    # barra por solapamiento de señales (no debería pasar con hold_bars>=1,
    # pero se asegura consistencia).
    exits = exits & (~entries)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits