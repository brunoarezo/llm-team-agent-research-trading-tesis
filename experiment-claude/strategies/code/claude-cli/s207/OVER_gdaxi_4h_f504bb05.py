import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "sma_n": (10, 100, "int"),
    "max_run": (0.5, 3.0, "float"),
    "hold_max": (1, 10, "int"),
}


def _session_markers(df):
    """
    Identifica, sin usar ninguna barra futura, la primera y la última barra
    4h de cada jornada de cotización.

    - is_first_of_day: la primera barra de cada día es trivialmente causal
      (solo depende de las barras vistas hasta ese momento dentro del día,
      vía cumcount).
    - is_last_of_day: NO se puede saber con certeza absoluta hasta ver la
      barra del día siguiente, así que se aproxima de forma 100% causal:
      se cuenta cuántas barras tuvo cada jornada YA COMPLETADA (día D-1,
      D-2, ...) y se usa la mediana móvil de esos conteos, desplazada un
      día, como número esperado de barras para la jornada actual. En
      cuanto el número de barras vistas hoy alcanza ese valor esperado,
      se marca esa barra (la primera que cruza el umbral, vía cumsum) como
      cierre de jornada. Esto nunca mira barras del día actual que aún no
      han ocurrido ni barras de días futuros: el valor esperado para el
      día D solo usa días estrictamente anteriores a D, cuyos datos están
      íntegramente en el pasado respecto a cualquier barra de D.
    """
    idx = df.index
    day = pd.Series(idx.normalize(), index=idx)

    # Posición de la barra dentro de su jornada (causal: cumcount solo usa
    # filas ya vistas, de la 0 a la actual).
    rank_in_day = day.groupby(day).cumcount()
    is_first_of_day = rank_in_day == 0

    # Número de barras de cada jornada, pero solo se usa el de jornadas ya
    # cerradas (shift(1) sobre la serie por día), nunca el de la jornada en
    # curso.
    unique_days = pd.Index(sorted(day.unique()))
    bars_per_day = day.value_counts().reindex(unique_days)
    expected_bars_hist = bars_per_day.shift(1).rolling(5, min_periods=1).median()
    expected_bars_today = day.map(expected_bars_hist)

    crossed = (rank_in_day + 1) >= expected_bars_today
    crossed = crossed.fillna(False)
    is_last_of_day = crossed & (crossed.groupby(day).cumsum() == 1)

    return is_first_of_day, is_last_of_day


def indicators(df, atr_n, sma_n, max_run, hold_max):
    high, low, close, open_ = df["high"], df["low"], df["close"], df["open"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close.replace(0, np.nan)

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    bar_return = (close - open_) / open_.replace(0, np.nan)

    is_first_of_day, is_last_of_day = _session_markers(df)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "sma": sma,
            "bar_return": bar_return,
            "max_run_threshold": max_run * atr_pct,
            "is_first_of_day": is_first_of_day.astype(int),
            "is_last_of_day": is_last_of_day.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, sma_n, max_run, hold_max):
    ind = indicators(df, atr_n, sma_n, max_run, hold_max)

    no_overextension = ind["bar_return"] <= ind["max_run_threshold"]
    trend_ok = df["close"] > ind["sma"]
    warmed_up = ind["atr"].notna() & ind["sma"].notna()

    is_last_of_day = ind["is_last_of_day"].astype(bool)
    is_first_of_day = ind["is_first_of_day"].astype(bool)

    entries = is_last_of_day & no_overextension & trend_ok & warmed_up
    entries = entries.fillna(False)

    # Salida natural: primera barra cerrada de la jornada siguiente.
    # Salida forzada: si han pasado hold_max barras desde la entrada sin
    # que aún se haya producido la salida natural (uso de shift positivo,
    # es decir, solo se mira hacia atrás desde la barra de salida).
    forced_exit = entries.shift(hold_max, fill_value=False)

    exits = (is_first_of_day | forced_exit).fillna(False)

    return entries, exits