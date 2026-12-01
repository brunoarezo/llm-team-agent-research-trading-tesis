import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (1, 5, "int"),   # horas transcurridas desde la apertura europea para evaluar la entrada
    "n_us": (2, 8, "int"),           # nº de barras horarias de la sesion americana usadas en el agregado
    "k": (0.2, 3.0, "float"),        # umbral de la señal en desviaciones típicas del agregado
    "hold_bars": (1, 6, "int"),      # barras que se mantiene la posición tras la entrada
}

# Horas de mercado (hora local CET) usadas para delimitar sesiones. Son
# constantes de calendario, no parámetros libres a optimizar.
EU_OPEN_HOUR = 8    # apertura aproximada de la sesión europea
US_START_HOUR = 15  # inicio aproximado de la sesión americana
US_END_HOUR = 22    # fin aproximado de la sesión americana


def _us_session_aggregate(df, n_us):
    """Retorno acumulado de las ultimas n_us barras de la sesion americana
    MAS RECIENTE ya cerrada, propagado (ffill, solo hacia adelante) hasta la
    siguiente vez que se actualiza. En ningun momento usa barras de la sesion
    americana en curso: mientras esa sesion no termina, el valor visible
    sigue siendo el de la sesion anterior."""
    hour = df.index.hour
    is_us = (hour >= US_START_HOUR) & (hour < US_END_HOUR)

    bar_ret = df["close"].pct_change()
    us_ret = bar_ret.where(is_us)

    # suma movil causal restringida a barras de sesion americana (contiguas
    # dentro de cada sesion, por lo que no mezcla dias distintos)
    us_roll = us_ret.rolling(n_us, min_periods=n_us).sum()

    # se propaga hacia adelante (ffill = causal, nunca hacia atras) para que
    # las barras de la sesion europea "vean" el ultimo valor cerrado
    agg = us_roll.where(is_us).ffill()
    return agg, is_us


def _rolling_session_std(agg):
    """Desviación típica del agregado calculada sobre las ultimas 100
    sesiones DISTINTAS (no barras), de forma causal."""
    changed = agg.ne(agg.shift(1)) & agg.notna()
    session_points = agg[changed]  # una entrada por sesion cerrada
    session_points_std = session_points.rolling(100, min_periods=20).std()
    # se reindexa a todas las barras y se propaga (ffill = causal)
    std_full = session_points_std.reindex(agg.index).ffill()
    return std_full


def indicators(df, hora_entrada, n_us, k, hold_bars):
    agg, is_us = _us_session_aggregate(df, n_us)
    std_full = _rolling_session_std(agg)

    zscore = agg / std_full.replace(0.0, np.nan)

    hour = df.index.hour
    entry_hour = EU_OPEN_HOUR + hora_entrada
    is_entry_time = pd.Series(hour == entry_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["us_session_return"] = agg
    out["us_session_std"] = std_full
    out["us_session_zscore"] = zscore
    out["threshold"] = k * std_full
    out["is_us_bar"] = is_us.astype(float)
    out["is_entry_time"] = is_entry_time.astype(float)
    return out


def generate_signals(df, hora_entrada, n_us, k, hold_bars):
    ind = indicators(df, hora_entrada, n_us, k, hold_bars)

    strong_positive = (
        (ind["us_session_return"] > 0)
        & (ind["us_session_return"] > k * ind["us_session_std"])
        & ind["us_session_std"].notna()
    )
    raw_entry = (ind["is_entry_time"] > 0) & strong_positive

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    raw_entry_vals = raw_entry.values

    i = 1  # se necesita una barra previa para el nivel de referencia
    while i < n:
        if raw_entry_vals[i]:
            entries.iloc[i] = True
            ref_close = close[i - 1]  # cierre de la barra previa a la entrada

            exit_i = None
            last_j = min(i + hold_bars, n - 1)
            for j in range(i + 1, last_j + 1):
                if close[j] < ref_close:
                    exit_i = j
                    break
            if exit_i is None:
                exit_i = last_j

            exits.iloc[exit_i] = True
            i = exit_i + 1
        else:
            i += 1

    return entries, exits