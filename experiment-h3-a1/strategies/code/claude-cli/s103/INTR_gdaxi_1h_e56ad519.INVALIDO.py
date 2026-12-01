import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.1, 2.0, "float"),      # umbral del hueco bajista, en múltiplos del ATR fraccional
    "atr_n": (5, 30, "int"),             # ventana (en barras de 1h) para el ATR de referencia
    "frac_rechazo": (0.05, 0.95, "float"),  # fracción del rango de la barra de apertura que debe recuperar el cierre desde el mínimo
    "hold_bars": (1, 8, "int"),          # barras máximas en la posición dentro de la misma sesión
    "stop_atr": (0.5, 4.0, "float"),     # stop de protección en múltiplos de ATR
}


def _session_day(df):
    # Día calendario de cada barra, usado para detectar la primera barra de cada sesión
    # (apertura) y para no cruzar de una sesión a la siguiente al buscar la salida.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, gap_min, atr_n, frac_rechazo, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    # True Range / ATR calculados solo con datos hasta la barra actual (sin lookahead).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    # ATR "conocido antes de la barra actual": refleja el régimen de volatilidad
    # previo a la apertura, no contaminado por el propio hueco que se está midiendo.
    atr_prev = atr.shift(1)
    atr_frac = atr_prev / prev_close

    # Hueco de apertura respecto al cierre de la sesión anterior.
    gap = open_ / prev_close - 1.0

    # Rechazo intrabarra: dónde queda el cierre dentro del rango de la barra de apertura.
    rng = high - low
    rechazo_frac = (close - low) / rng.replace(0.0, np.nan)

    day = _session_day(df)
    is_open_bar = (day != day.shift(1)).fillna(True)

    out = pd.DataFrame(
        {
            "gap": gap,
            "atr": atr,
            "atr_prev": atr_prev,
            "atr_frac": atr_frac,
            "rechazo_frac": rechazo_frac,
            "is_open_bar": is_open_bar.astype(float),
            "prev_close": prev_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_min, atr_n, frac_rechazo, hold_bars, stop_atr):
    ind = indicators(df, gap_min, atr_n, frac_rechazo, hold_bars, stop_atr)

    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    days = df.index.date

    is_open_bar = ind["is_open_bar"].fillna(0.0).to_numpy() > 0.5
    gap = ind["gap"].to_numpy()
    atr_frac = ind["atr_frac"].to_numpy()
    atr_prev = ind["atr_prev"].to_numpy()
    rechazo_frac = ind["rechazo_frac"].to_numpy()
    prev_close = ind["prev_close"].to_numpy()

    with np.errstate(invalid="ignore"):
        gap_cond = gap < (-gap_min * atr_frac)
        rechazo_cond = rechazo_frac >= frac_rechazo

    valid = (
        is_open_bar
        & gap_cond
        & rechazo_cond
        & ~np.isnan(gap)
        & ~np.isnan(atr_frac)
        & ~np.isnan(rechazo_frac)
        & ~np.isnan(prev_close)
        & ~np.isnan(atr_prev)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(valid)[0]

    for i in entry_positions:
        entries.iloc[i] = True

        entry_price = close[i]
        target = prev_close[i]              # hueco cerrado -> objetivo cumplido
        stop_price = entry_price - stop_atr * atr_prev[i]
        day_i = days[i]

        max_j = min(i + hold_bars, n - 1)
        exit_pos = None
        last_same_day = i

        for j in range(i + 1, max_j + 1):
            if days[j] != day_i:
                break
            last_same_day = j
            if close[j] >= target or close[j] <= stop_price:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = last_same_day

        if exit_pos == i:
            # No hay barra posterior disponible en la misma sesión: forzar
            # la salida en la barra siguiente existente para no dejar la
            # posición abierta indefinidamente.
            exit_pos = min(i + 1, n - 1)

        exits.iloc[exit_pos] = True

    return entries, exits