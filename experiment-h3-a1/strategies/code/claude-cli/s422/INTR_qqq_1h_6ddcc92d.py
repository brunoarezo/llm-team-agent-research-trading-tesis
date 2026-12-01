import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_dia": (0.15, 0.80, "float"),
    "media_larga": (50, 220, "int"),
    "stop_atr": (1.0, 3.0, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_dia, media_larga, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sess = _session_id(df.index)

    # Open de la sesión (primer open del día), conocido desde la primera barra
    session_open = open_.groupby(sess).transform("first")

    # Retorno acumulado intradía hasta la barra actual (solo pasado/presente)
    intraday_return = (close - session_open) / session_open

    # Rango diario (high-low en %) por sesión, usando solo barras ya cerradas
    # hasta el momento (expansión progresiva dentro del día)
    running_high = high.groupby(sess).cummax()
    running_low = low.groupby(sess).cummin()
    daily_range_pct = (running_high - running_low) / session_open

    # ATR diario normalizado: media de los rangos diarios COMPLETOS de las
    # últimas 20 sesiones anteriores (no incluye la sesión en curso, se usa
    # el rango final del día ya cerrado)
    daily_range_final = daily_range_pct.groupby(sess).transform("last")
    # Serie por día (una fila por sesión) para calcular la media móvil de 20
    # sesiones previas, luego remapeada a cada barra de ese día.
    day_last_idx = daily_range_final.groupby(sess).apply(lambda s: s.index[-1])
    per_day_range = daily_range_final.groupby(sess).last()
    atr_diario_norm_per_day = per_day_range.rolling(20, min_periods=5).mean().shift(1)
    atr_diario_norm = sess.map(atr_diario_norm_per_day)
    atr_diario_norm.index = df.index

    # Media simple de cierre de media_larga barras (solo pasado)
    sma_larga = close.rolling(media_larga, min_periods=media_larga).mean()

    # ATR(14) horario clásico para el stop
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "intraday_return": intraday_return,
            "daily_range_pct_running": daily_range_pct,
            "atr_diario_norm": atr_diario_norm,
            "sma_larga": sma_larga,
            "atr14": atr14,
            "umbral_efectivo": umbral_dia * atr_diario_norm,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_dia, media_larga, stop_atr):
    close = df["close"]
    sess = _session_id(df.index)

    ind = indicators(df, umbral_dia, media_larga, stop_atr)

    # Posición de la barra dentro de la sesión (0 = primera barra del día)
    bar_pos = sess.groupby(sess).cumcount() if hasattr(sess.groupby(sess), "cumcount") else None
    # pandas no tiene cumcount en groupby de Series directamente; usamos transform con rango
    bar_index_in_day = sess.groupby(sess).transform(lambda s: pd.Series(range(len(s)), index=s.index))
    bars_per_day = sess.groupby(sess).transform("size")
    is_last_bar = bar_index_in_day == (bars_per_day - 1)
    is_second_to_last_bar = bar_index_in_day == (bars_per_day - 2)

    filtro_magnitud = ind["intraday_return"] > ind["umbral_efectivo"]
    filtro_tendencia = close > ind["sma_larga"]

    entries_raw = is_second_to_last_bar & filtro_magnitud & filtro_tendencia & ind["atr_diario_norm"].notna() & ind["sma_larga"].notna()

    entries = entries_raw.fillna(False)

    # Salida: al cierre de la última barra de la sesión regular, siempre.
    exits_session_end = is_last_bar.fillna(False)

    # Stop intrabarra: si durante la barra de entrada (o la última barra)
    # el precio cae por debajo de entrada - stop_atr*ATR14, se sale.
    # Se evalúa barra a barra usando solo datos de esa misma barra (low)
    # comparado contra el nivel de entrada fijado en la barra anterior,
    # sin mirar al futuro.
    entry_price = close.where(entries).groupby(sess).ffill()
    stop_level = entry_price - stop_atr * ind["atr14"].groupby(sess).ffill()
    stop_hit = (df["low"] <= stop_level) & entry_price.notna()

    exits = (exits_session_end | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits