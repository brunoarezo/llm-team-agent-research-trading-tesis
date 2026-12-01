import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (13, 15, "int"),
    "rango_pct": (0.30, 0.70, "float"),
    "ma_corto": (5, 30, "int"),
    "ventana_dias": (30, 90, "int"),
    "hold_bars": (12, 20, "int"),
}


def _session_stats(df, hora_cierre):
    """Para cada barra, calcula el día de sesión (fecha) y el rango
    intradía acumulado (max high - min low) / close usando solo
    barras cerradas hasta la barra actual (incluida)."""
    fecha = df.index.normalize()
    high_cum = df.groupby(fecha)["high"].cummax()
    low_cum = df.groupby(fecha)["low"].cummin()
    rango_intradia = (high_cum - low_cum) / df["close"]
    return fecha, rango_intradia


def indicators(df, hora_cierre, rango_pct, ma_corto, ventana_dias, hold_bars):
    fecha, rango_intradia = _session_stats(df, hora_cierre)

    # Rango final de cada día = último valor de rango_intradia observado
    # ese día. Se propaga hacia adelante dentro del propio día (ya lo es,
    # por construcción de cummax/cummin), y se toma el valor de la barra
    # de cierre para representar el "rango del día" una vez conocido.
    es_barra_cierre = df.index.hour == hora_cierre

    # Serie con el rango del día solo en la barra de cierre; el resto NaN.
    rango_dia_en_cierre = rango_intradia.where(es_barra_cierre)

    # Para poder comparar el rango de "hoy hasta ahora" contra el
    # histórico de rangos finales de días PREVIOS (no el actual), se
    # construye la serie de rangos finales por día, desplazada por día
    # (no por barra) para no usar el día en curso.
    rango_dia_series = rango_dia_en_cierre.dropna()
    # percentil rolling sobre los últimos ventana_dias valores diarios
    # ya conocidos (shift(1) para excluir el día que se está evaluando).
    pct_rank = (
        rango_dia_series.rolling(window=ventana_dias, min_periods=10)
        .apply(lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan, raw=True)
    )
    # Reindexar al índice completo, propagando el último percentil
    # conocido (información solo de días ya cerrados) hacia adelante
    # hasta la siguiente barra de cierre.
    pct_rank_full = pct_rank.reindex(df.index)
    # ffill: el percentil calculado en el cierre del día D es válido
    # (información pasada) para las barras del día D+1 en adelante.
    pct_rank_full = pct_rank_full.ffill()

    ma = df["close"].rolling(window=ma_corto, min_periods=ma_corto).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_intradia_acumulado"] = rango_intradia
    out["rango_dia_en_cierre"] = rango_dia_en_cierre
    out["percentil_rango_previo"] = pct_rank_full
    out["ma_corto"] = ma
    out["es_barra_cierre"] = es_barra_cierre
    out["fecha_sesion"] = fecha
    return out


def generate_signals(df, hora_cierre, rango_pct, ma_corto, ventana_dias, hold_bars):
    ind = indicators(df, hora_cierre, rango_pct, ma_corto, ventana_dias, hold_bars)

    es_barra_cierre = ind["es_barra_cierre"]

    # Condición (a): el rango intradía acumulado hasta la barra de cierre
    # actual, comparado contra el percentil histórico de rangos finales
    # de días previos (ya conocidos, sin usar el día en curso).
    rango_actual_en_cierre = ind["rango_intradia_acumulado"].where(es_barra_cierre)

    # Umbral: percentil rango_pct de los últimos ventana_dias valores
    # diarios previos, calculado igual que en indicators pero devolviendo
    # directamente el valor umbral (no el rango del propio día).
    rango_dia_series = ind["rango_dia_en_cierre"].dropna()
    umbral_rolling = rango_dia_series.rolling(
        window=ventana_dias, min_periods=10
    ).apply(lambda x: np.quantile(x[:-1], rango_pct) if len(x) > 1 else np.nan, raw=True)
    umbral_full = umbral_rolling.reindex(df.index).ffill()

    condicion_rango = pd.Series(False, index=df.index)
    mask_cierre = es_barra_cierre & rango_actual_en_cierre.notna() & umbral_full.notna()
    condicion_rango.loc[mask_cierre] = (
        rango_actual_en_cierre.loc[mask_cierre] < umbral_full.loc[mask_cierre]
    )

    # Condición (b): close por encima de su media móvil corta, en la
    # propia barra de cierre.
    condicion_tendencia = df["close"] > ind["ma_corto"]

    entries = (es_barra_cierre & condicion_rango & condicion_tendencia).fillna(False)

    # Salida: hold_bars barras después de la entrada (cubre el hueco de
    # cierre a reapertura de la sesión siguiente).
    idx_pos = np.arange(len(df))
    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < len(df)]

    exits = pd.Series(False, index=df.index)
    exits.iloc[exit_positions] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits