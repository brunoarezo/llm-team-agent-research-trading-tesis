import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.005, 0.03, "float"),
    "gap_max": (0.02, 0.08, "float"),
    "ma_largo": (50, 250, "int"),
    "rango_max": (1.0, 3.0, "float"),
    "range_win": (10, 40, "int"),
}


def _session_table(df):
    # Clave de sesión por fecha (normalizada), sin depender de una freq fija
    # en el DatetimeIndex -> evita NullFrequencyError al no usar Index.shift().
    date_key = pd.Series(df.index.normalize(), index=df.index)

    sess = (
        df.groupby(date_key)
        .agg(
            s_open=("open", "first"),
            s_close=("close", "last"),
            s_high=("high", "max"),
            s_low=("low", "min"),
        )
        .sort_index()
    )
    return date_key, sess


def indicators(df, gap_min, gap_max, ma_largo, rango_max, range_win):
    date_key, sess = _session_table(df)

    # Cierre de la sesión anterior YA completada (shift(1) hacia atrás sobre
    # una Series normal, no sobre el índice -> no requiere freq).
    prev_close = sess["s_close"].shift(1)

    # Gap de apertura de la sesión actual vs cierre de la sesión previa.
    # Es conocido desde la primera barra de la sesión actual: no hay lookahead.
    gap_pct = (sess["s_open"] - prev_close) / prev_close

    # Rango de la sesión (solo se conoce completo al cerrar la sesión) y su
    # media de las range_win sesiones previas ya completadas (shift(1) antes
    # de la media móvil, para no incluir la sesión actual).
    s_range = sess["s_high"] - sess["s_low"]
    range_mean_prev = s_range.shift(1).rolling(range_win, min_periods=range_win).mean()
    range_threshold = rango_max * range_mean_prev

    # Régimen: SMA causal sobre el cierre horario.
    sma = df["close"].rolling(ma_largo, min_periods=ma_largo).mean()

    # Primera y última barra de cada sesión regular, identificadas por la
    # hora del reloj (horario de sesión), sin usar shift(-1) ni información
    # de precios futuros.
    last_hour = df.index.hour.max()
    first_hour = df.index.hour.min()
    is_last = pd.Series(df.index.hour == last_hour, index=df.index)
    is_first = pd.Series(df.index.hour == first_hour, index=df.index)

    # El gap ya es conocido desde el inicio de la sesión -> se puede difundir
    # a toda la sesión sin fuga de información futura.
    gap_pct_row = date_key.map(gap_pct)

    # El rango de sesión y su umbral solo son conocidos al cerrar la sesión:
    # se exponen únicamente en la última barra, NaN en el resto para no
    # sugerir información que aún no existía en esas barras.
    s_range_row = date_key.map(s_range).where(is_last)
    range_threshold_row = date_key.map(range_threshold).where(is_last)

    out = pd.DataFrame(index=df.index)
    out["gap_pct"] = gap_pct_row
    out["sma_largo"] = sma
    out["session_range"] = s_range_row
    out["range_threshold"] = range_threshold_row
    out["is_first_bar"] = is_first.astype(float)
    out["is_last_bar"] = is_last.astype(float)
    return out


def generate_signals(df, gap_min, gap_max, ma_largo, rango_max, range_win):
    ind = indicators(df, gap_min, gap_max, ma_largo, rango_max, range_win)

    gap_adverso = -ind["gap_pct"]
    gap_ok = (
        (ind["gap_pct"] < 0)
        & (gap_adverso >= gap_min)
        & (gap_adverso <= gap_max)
    )

    regime_ok = df["close"] > ind["sma_largo"]
    range_ok = ind["session_range"] <= ind["range_threshold"]

    is_last = ind["is_last_bar"] > 0
    is_first = ind["is_first_bar"] > 0

    entries = is_last & gap_ok & regime_ok & range_ok
    entries = entries.fillna(False).astype(bool)

    # Salida en el cierre de la primera barra de la sesión siguiente,
    # cobrando el gap nocturno.
    exits = is_first.fillna(False).astype(bool)

    return entries, exits