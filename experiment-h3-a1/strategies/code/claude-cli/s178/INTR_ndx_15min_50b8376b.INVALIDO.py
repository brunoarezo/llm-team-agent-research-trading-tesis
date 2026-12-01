import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: reversion tras racha de venta acelerada (tics) en NDX 15min,
# evitando la primera y la ultima media hora de la sesion americana.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_barras": (2, 6, "int"),        # longitud minima de la racha bajista
    "mult_tics": (1.1, 4.0, "float"), # multiplo de volumen (tics) exigido en la barra de senal
    "n_vol": (15, 80, "int"),         # ventana para la media movil de volumen de referencia
    "pct_rango": (0.15, 0.5, "float"),# fraccion superior del rango que NO debe alcanzar el cierre
    "hold_max": (3, 20, "int"),       # barras maximas en la operacion
}

# Horario de la sesion americana (asumido en hora local del instrumento)
_SESSION_OPEN_MIN = 9 * 60 + 30    # 09:30
_SESSION_CLOSE_MIN = 16 * 60       # 16:00
_EDGE_BUFFER_MIN = 30              # primera y ultima media hora excluidas


def _consecutive_true(bool_series):
    """Cuenta consecutiva de True terminando en cada barra (sin usar futuro)."""
    b = bool_series.fillna(False)
    grp = (~b).cumsum()
    return b.astype(int).groupby(grp).cumsum()


def indicators(df, n_barras, mult_tics, n_vol, pct_rango, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # racha de cierres consecutivos a la baja, terminada en la barra actual
    down_bar = close < close.shift(1)
    down_streak = _consecutive_true(down_bar)

    # volumen (tics) de la barra actual frente a la media de las n_vol barras PREVIAS
    avg_vol_prev = volume.shift(1).rolling(n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / avg_vol_prev.replace(0, np.nan)
    vol_ratio = vol_ratio.fillna(0.0)

    # posicion del cierre dentro de su propio rango (0 = en el minimo, 1 = en el maximo)
    rng = high - low
    close_pos = np.where(rng > 0, (close - low) / rng, 0.0)
    close_pos = pd.Series(close_pos, index=df.index)

    # minutos desde medianoche y bandera de ventana horaria valida
    minutes_of_day = df.index.hour * 60 + df.index.minute
    in_session = (minutes_of_day >= _SESSION_OPEN_MIN) & (minutes_of_day < _SESSION_CLOSE_MIN)
    not_first_half_hour = minutes_of_day >= (_SESSION_OPEN_MIN + _EDGE_BUFFER_MIN)
    not_last_half_hour = minutes_of_day < (_SESSION_CLOSE_MIN - _EDGE_BUFFER_MIN)
    valid_time = pd.Series(
        (in_session & not_first_half_hour & not_last_half_hour).astype(int),
        index=df.index,
    )

    return pd.DataFrame(
        {
            "down_streak": down_streak,
            "vol_ratio": vol_ratio,
            "close_pos": close_pos,
            "valid_time": valid_time,
        },
        index=df.index,
    )


def generate_signals(df, n_barras, mult_tics, n_vol, pct_rango, hold_max):
    ind = indicators(df, n_barras, mult_tics, n_vol, pct_rango, hold_max)

    candidate = (
        (ind["down_streak"] >= n_barras)
        & (ind["vol_ratio"] > mult_tics)
        & (ind["close_pos"] <= pct_rango)
        & (ind["valid_time"] == 1)
    )
    candidate = candidate.fillna(False).to_numpy()

    high_arr = df["high"].to_numpy()
    close_arr = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = 0.0
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if candidate[i]:
                in_position = True
                entry_high = high_arr[i]
                bars_since_entry = 0
                entries[i] = True
        else:
            bars_since_entry += 1
            if close_arr[i] > entry_high or bars_since_entry >= hold_max:
                exits[i] = True
                in_position = False
                entry_high = 0.0
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits