import pandas as pd
import numpy as np

# --- Constantes estructurales fijas (no son parámetros de curva) ---
# Hora del servidor en la que abre la sesión de Londres y duración aproximada
# de esa sesión. Son hechos de calendario/mercado, no parámetros a optimizar.
LONDON_OPEN_HOUR = 8
LONDON_SESSION_HOURS = 8
# Periodo estándar de ATR y barras máximas de tenencia (no exceden la sesión).
ATR_N = 14
HOLD_BARS = 6

PARAM_SPACE = {
    "noct_bars": (4, 14, "int"),
    "k_ext": (0.3, 3.0, "float"),
    "ma_lento": (20, 100, "int"),
    "tp_frac": (0.2, 1.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    close_prev = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - close_prev).abs(),
            (df["low"] - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)


def indicators(df, noct_bars, k_ext, ma_lento, tp_frac, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_prev = close.shift(1)

    tr = _true_range(df)
    atr = tr.rolling(ATR_N).mean()
    atr_prev = atr.shift(1)

    ma_slow_prev = close.rolling(ma_lento).mean().shift(1)

    # Ventana nocturna: noct_bars barras que terminan justo antes de la
    # barra actual (todas ya cerradas y conocidas antes de que empiece t).
    ret_noct = close.shift(1) / close.shift(noct_bars + 1) - 1.0
    rango_noct = (
        high.shift(1).rolling(noct_bars).max()
        - low.shift(1).rolling(noct_bars).min()
    )

    # Bloque de LONDON_SESSION_HOURS barras inmediatamente anterior a la
    # ventana nocturna, usado como proxy de la sesión de Londres previa.
    rango_london_prev = (
        high.shift(noct_bars + 1).rolling(LONDON_SESSION_HOURS).max()
        - low.shift(noct_bars + 1).rolling(LONDON_SESSION_HOURS).min()
    )

    is_london_open = (df.index.hour == LONDON_OPEN_HOUR).astype(int)
    is_london_open = pd.Series(is_london_open, index=df.index)

    # Niveles hipotéticos de salida si se entrara en esta barra (informativos,
    # muestran el efecto de tp_frac y stop_atr de forma continua).
    tp_level = close_prev * (1.0 + tp_frac * ret_noct.abs())
    sl_level = close_prev - stop_atr * atr_prev

    out = pd.DataFrame(
        {
            "ret_noct": ret_noct,
            "atr_prev": atr_prev,
            "rango_noct": rango_noct,
            "rango_london_prev": rango_london_prev,
            "ma_slow_prev": ma_slow_prev,
            "close_prev": close_prev,
            "is_london_open": is_london_open,
            "tp_level": tp_level,
            "sl_level": sl_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, noct_bars, k_ext, ma_lento, tp_frac, stop_atr):
    ind = indicators(df, noct_bars, k_ext, ma_lento, tp_frac, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_ = df["open"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    ret_noct = ind["ret_noct"].to_numpy()
    atr_prev = ind["atr_prev"].to_numpy()
    rango_noct = ind["rango_noct"].to_numpy()
    rango_london_prev = ind["rango_london_prev"].to_numpy()
    ma_slow_prev = ind["ma_slow_prev"].to_numpy()
    close_prev = ind["close_prev"].to_numpy()
    is_london_open = ind["is_london_open"].to_numpy()

    i = 0
    while i < n:
        valid = (
            is_london_open[i] == 1
            and not np.isnan(ret_noct[i])
            and not np.isnan(atr_prev[i])
            and not np.isnan(rango_noct[i])
            and not np.isnan(rango_london_prev[i])
            and not np.isnan(ma_slow_prev[i])
            and not np.isnan(close_prev[i])
        )
        if valid:
            cond_extension = ret_noct[i] < -k_ext * (atr_prev[i] / close_prev[i])
            cond_sin_flujo = rango_noct[i] < rango_london_prev[i]
            cond_tendencia = close_prev[i] > ma_slow_prev[i]

            if cond_extension and cond_sin_flujo and cond_tendencia:
                entries.iat[i] = True

                entry_price = open_[i]
                entry_atr = atr_prev[i]
                tp_target = entry_price * (1.0 + tp_frac * abs(ret_noct[i]))
                sl_target = entry_price - stop_atr * entry_atr

                exit_idx = None
                bars_held = 0
                j = i
                while j < n - 1:
                    j += 1
                    bars_held += 1
                    if high[j] >= tp_target or low[j] <= sl_target or bars_held >= HOLD_BARS:
                        exit_idx = j
                        break

                if exit_idx is None:
                    exit_idx = n - 1

                exits.iat[exit_idx] = True
                i = exit_idx
        i += 1

    return entries, exits