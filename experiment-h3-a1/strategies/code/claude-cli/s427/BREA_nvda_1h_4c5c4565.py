import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (1, 5, "int"),
    "vol_filter_mult": (0.5, 3.0, "float"),
    "atr_stop_mult": (0.5, 4.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def _day_key(df):
    # Clave de día calendario (solo agrupa; no usa valores de precio/volumen).
    idx = df.index
    if hasattr(idx, "normalize"):
        return idx.normalize()
    return pd.Index(pd.to_datetime(idx).date, name="day")


def indicators(df, or_bars, vol_filter_mult, atr_stop_mult, hold_bars):
    day = pd.Series(_day_key(df), index=df.index)

    # Posición de la barra dentro del día (0, 1, 2, ...). cumcount() solo
    # cuenta filas ya vistas dentro del grupo -> causal.
    bar_pos = df.groupby(day).cumcount()

    # Rango de apertura: usamos expanding().max()/min() DENTRO del día, que en
    # cada fila solo usa barras hasta esa fila inclusive (causal). El valor
    # queda "congelado" justo cuando se completa la barra or_bars-ésima
    # (bar_pos == or_bars - 1) y luego se propaga hacia adelante con ffill
    # (ffill de pandas por grupo no cruza el límite del día ni mira futuro).
    running_high = df.groupby(day)["high"].transform(lambda s: s.expanding().max())
    running_low = df.groupby(day)["low"].transform(lambda s: s.expanding().min())

    or_high_point = running_high.where(bar_pos == (or_bars - 1))
    or_low_point = running_low.where(bar_pos == (or_bars - 1))

    or_high = or_high_point.groupby(day).ffill()
    or_low = or_low_point.groupby(day).ffill()
    # Antes de que el rango de apertura se complete, no existe valor (NaN);
    # esto es correcto y evita cualquier filtración de barras futuras.

    # ATR(14) estándar, puramente retrospectivo.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    # Mediana de volumen en la misma posición horaria durante los 20 días
    # hábiles ANTERIORES: agrupamos por posición intradía (bar_pos) -> cada
    # grupo contiene una fila por día en esa posición, ordenadas en el
    # tiempo; shift(1) excluye el día actual y rolling(20) mira solo hacia
    # atrás. 100% causal.
    vol_median_prev20 = df.groupby(bar_pos)["volume"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).median()
    )

    out = pd.DataFrame(
        {
            "bar_pos": bar_pos.astype(float),
            "or_high": or_high,
            "or_low": or_low,
            "atr": atr,
            "vol_median_prev20": vol_median_prev20,
        },
        index=df.index,
    )
    return out


def generate_signals(df, or_bars, vol_filter_mult, atr_stop_mult, hold_bars):
    ind = indicators(df, or_bars, vol_filter_mult, atr_stop_mult, hold_bars)
    day = pd.Series(_day_key(df), index=df.index)

    bar_pos = ind["bar_pos"]
    or_high = ind["or_high"]
    atr = ind["atr"]
    vol_med = ind["vol_median_prev20"]

    # Candidato a ruptura: cierre por encima del máximo del rango de
    # apertura (ya completado -> bar_pos >= or_bars, nunca la propia barra
    # del rango), con volumen por encima del filtro.
    breakout_raw = (
        (bar_pos >= or_bars)
        & (df["close"] > or_high)
        & (df["volume"] > vol_filter_mult * vol_med)
    )

    # Una sola entrada por día: la primera barra de ruptura de cada día.
    breakout_cumcount = breakout_raw.groupby(day).cumsum()
    entries = breakout_raw & (breakout_cumcount == 1)

    n = len(df)
    exit_flags = np.zeros(n, dtype=bool)

    day_arr = day.values
    close_arr = df["close"].values
    low_arr = df["low"].values
    atr_arr = atr.values

    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        entry_day = day_arr[i]
        entry_low = low_arr[i]
        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            stop_level = -np.inf
        else:
            stop_level = entry_low - atr_stop_mult * entry_atr

        exit_pos = None
        for j in range(i + 1, n):
            # Toda decisión en j usa solo información disponible EN j
            # (su propio cierre y su propio día) y datos fijados al momento
            # de la entrada (stop_level, entry_day) -> nada de futuro.
            if day_arr[j] != entry_day:
                # Empezó una nueva sesión: no se sostiene la posición
                # durante el hueco nocturno -> salida forzada aquí.
                exit_pos = j
                break
            if close_arr[j] < stop_level:
                exit_pos = j
                break
            if (j - i) >= hold_bars:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = n - 1
        exit_flags[exit_pos] = True

    exits = pd.Series(exit_flags, index=df.index, dtype=bool)
    entries = entries.fillna(False).astype(bool)

    return entries, exits