import numpy as np
import pandas as pd
import math

# Definición fija de sesiones (no son parámetros libres: son la convención de
# mercado que sustenta la tesis, no algo que se deba optimizar). Todo el
# cálculo posterior es estrictamente causal respecto de estas ventanas.
ASIAN_START_HOUR = 0.0     # 00:00 -> abre la sesión asiática de referencia
EUROPE_OPEN_HOUR = 7.0     # 07:00 -> abre la sesión europea (Londres)
EUROPE_CLOSE_HOUR = 16.0   # 16:00 -> cierre de la sesión europea operable
BAR_HOURS = 0.5            # timeframe de 30min

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "margen_atr": (0.05, 1.5, "float"),
    "rango_max_pct": (0.3, 3.0, "float"),
    "hold_max": (4, 48, "int"),
}


def _session_features(df, n_atr):
    """Calcula, de forma estrictamente causal, el ATR y los niveles de la
    sesión asiática que quedan disponibles para operar la sesión europea.

    - El ATR usado en cada barra se calcula con `shift(1)`: solo usa rango
      verdadero de barras estrictamente ANTERIORES a la barra actual.
    - El máximo/mínimo asiático se construye con `cummax`/`cummin` (operan
      barra a barra, solo hacia atrás dentro del día) y luego se propaga
      hacia adelante con `ffill` (que solo repite el último valor YA
      conocido, nunca uno futuro). El nivel que llega a las barras europeas
      es exactamente el que quedó fijado en la última barra asiática del
      mismo día, que siempre es cronológicamente anterior.
    """
    idx = df.index
    hour = idx.hour + idx.minute / 60.0
    day = idx.normalize()
    day_series = pd.Series(day, index=df.index)

    is_asian = (hour >= ASIAN_START_HOUR) & (hour < EUROPE_OPEN_HOUR)
    is_european = (hour >= EUROPE_OPEN_HOUR) & (hour < EUROPE_CLOSE_HOUR)
    is_last_european_bar = np.isclose(hour, EUROPE_CLOSE_HOUR - BAR_HOURS)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_raw = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr = atr_raw.shift(1)  # volatilidad conocida ANTES de que abra la barra actual

    asian_high_running = high.where(is_asian).groupby(day_series).cummax()
    asian_low_running = low.where(is_asian).groupby(day_series).cummin()

    # ffill solo repite hacia adelante el último valor ya observado dentro
    # del mismo día: nunca toma un valor de una barra futura.
    asian_high = asian_high_running.groupby(day_series).ffill()
    asian_low = asian_low_running.groupby(day_series).ffill()
    asian_range = asian_high - asian_low

    return {
        "atr": atr,
        "asian_high": asian_high,
        "asian_low": asian_low,
        "asian_range": asian_range,
        "is_asian": pd.Series(is_asian, index=df.index),
        "is_european": pd.Series(is_european, index=df.index),
        "is_last_european_bar": pd.Series(is_last_european_bar, index=df.index),
        "day": day_series,
    }


def indicators(df, n_atr, margen_atr, rango_max_pct, hold_max):
    feats = _session_features(df, n_atr)
    atr = feats["atr"]
    asian_high = feats["asian_high"]
    asian_low = feats["asian_low"]
    asian_range = feats["asian_range"]

    breakout_level = asian_high + margen_atr * atr
    range_threshold = rango_max_pct * atr
    dist_to_breakout = df["close"] - breakout_level

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_range"] = asian_range
    out["range_threshold"] = range_threshold
    out["breakout_level"] = breakout_level
    out["dist_to_breakout"] = dist_to_breakout
    out["is_asian"] = feats["is_asian"].astype(float)
    out["is_european"] = feats["is_european"].astype(float)
    return out


def generate_signals(df, n_atr, margen_atr, rango_max_pct, hold_max):
    feats = _session_features(df, n_atr)
    atr = feats["atr"]
    asian_high = feats["asian_high"]
    asian_range = feats["asian_range"]
    is_european = feats["is_european"].values
    is_last_european_bar = feats["is_last_european_bar"].values
    day = feats["day"].values

    breakout_level = (asian_high + margen_atr * atr).values
    range_threshold = (rango_max_pct * atr).values
    asian_high_v = asian_high.values
    asian_range_v = asian_range.values
    close = df["close"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    entered_today = False
    current_day = None

    for i in range(n):
        d = day[i]
        if d != current_day:
            current_day = d
            entered_today = False

        if in_position:
            bars_held += 1
            exit_now = False
            # invalidación: el cierre vuelve a perder el máximo asiático
            if close[i] < asian_high_v[i]:
                exit_now = True
            # fin de la sesión europea del día
            if is_last_european_bar[i]:
                exit_now = True
            # límite de barras en la posición
            if bars_held >= hold_max:
                exit_now = True
            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if (
                (not entered_today)
                and is_european[i]
                and not is_last_european_bar[i]
                and close[i] > breakout_level[i]
                and asian_range_v[i] < range_threshold[i]
            ):
                entries[i] = True
                in_position = True
                bars_held = 0
                entered_today = True

    # cierre forzado si queda una posición abierta al final de los datos
    if in_position and n > 0:
        exits[n - 1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits