import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 12, "int"),
    "drop_sigma": (1.0, 4.0, "float"),
    "absorb_frac": (0.3, 0.8, "float"),
    "trend_bars": (100, 800, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, drop_bars, drop_sigma, absorb_frac, trend_bars, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las últimas drop_bars barras (solo datos pasados).
    ret = close / close.shift(drop_bars) - 1.0

    # Volatilidad reciente de ese mismo retorno, calculada con ventana móvil
    # (trailing, nunca centrada) sobre las últimas 500 barras.
    roll_std = ret.rolling(window=500, min_periods=100).std()

    # Posición del cierre dentro del rango de la propia barra: 0 = cierre en
    # el low, 1 = cierre en el high. Mide la absorción intrabarra.
    rng = (high - low).replace(0.0, np.nan)
    absorb_ratio = (close - low) / rng

    # Media móvil de medio plazo para el filtro de régimen.
    sma_trend = close.rolling(window=trend_bars, min_periods=trend_bars).mean()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "ret": ret,
            "roll_std": roll_std,
            "absorb_ratio": absorb_ratio,
            "sma_trend": sma_trend,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_bars, drop_sigma, absorb_frac, trend_bars, hold_bars):
    ind = indicators(df, drop_bars, drop_sigma, absorb_frac, trend_bars, hold_bars)

    # Ventana horaria de baja profundidad [21:00, 03:00) UTC. Al cruzar la
    # medianoche la condición correcta es un OR entre los dos tramos, nunca
    # un AND (un AND aquí sería siempre falso y la señal jamás dispararía).
    hour = ind["hour"]
    window_cond = (hour >= 21) | (hour < 3)

    # Cascada: retorno muy por debajo de -drop_sigma desviaciones típicas.
    drop_cond = ind["ret"] < (-drop_sigma * ind["roll_std"])

    # Absorción intrabarra: el cierre queda en la parte alta del rango.
    absorb_cond = ind["absorb_ratio"] > absorb_frac

    # Régimen de medio plazo no roto.
    regime_cond = df["close"] > ind["sma_trend"]

    signal = (window_cond & drop_cond & absorb_cond & regime_cond).fillna(False)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    signal_arr = signal.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_bar = -1
    entry_high = np.nan
    trigger_low = np.nan

    for i in range(1, n):
        if not in_pos:
            # La señal se confirma al cierre de la barra i-1; se entra en la
            # apertura de la barra siguiente (i).
            if signal_arr[i - 1]:
                entries_arr[i] = True
                in_pos = True
                entry_bar = i
                entry_high = high[i]        # high de la barra de entrada
                trigger_low = low[i - 1]    # low de la barra que disparó la señal
        else:
            bars_held = i - entry_bar
            exit_now = False
            if close[i] > entry_high:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            elif close[i] < trigger_low:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_pos = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits