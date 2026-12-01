import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 22, "int"),       # hora UTC a partir de la cual se considera "tramo de cierre" del viernes
    "n_atr": (5, 30, "int"),              # periodo del ATR usado como unidad de medida de la debilidad
    "umbral_debilidad": (0.1, 3.0, "float"),  # descuento minimo (en ATR) exigido para entrar / recuperacion para salir
    "hold_bars": (1, 10, "int"),          # barras tras la reapertura antes de salir por tiempo
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_entrada, n_atr, umbral_debilidad, hold_bars):
    close = df["close"]
    open_ = df["open"]

    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # Apertura de la sesion diaria: usa solo el primer dato ya conocido de cada
    # dia (cronologicamente anterior o igual a la barra actual), sin mirar
    # barras futuras de otros dias.
    day_key = df.index.date
    session_open = open_.groupby(day_key).transform("first")

    session_return = close - session_open
    session_return_atr = session_return / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_open"] = session_open
    out["session_return_atr"] = session_return_atr
    out["dayofweek"] = df.index.dayofweek
    out["hour"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, n_atr, umbral_debilidad, hold_bars):
    ind = indicators(df, hora_entrada, n_atr, umbral_debilidad, hold_bars)

    atr = ind["atr"].to_numpy()
    session_return_atr = ind["session_return_atr"].to_numpy()
    dow = ind["dayofweek"].to_numpy()
    hour = ind["hour"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = ~np.isnan(atr) & ~np.isnan(session_return_atr)
    # Tramo tardio del viernes: desde hora_entrada en adelante (umbral, no hora
    # exacta, para no depender de que el dataset tenga esa hora concreta).
    is_friday_late = (dow == 4) & (hour >= hora_entrada)
    # Debilidad: el precio ya cayo al menos umbral_debilidad*ATR desde la
    # apertura de la sesion del viernes -> venta forzada antes del cierre.
    weak = session_return_atr <= -umbral_debilidad
    candidate = is_friday_late & weak & valid

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            recovered = (close[i] - entry_price) >= umbral_debilidad * entry_atr
            timed_out = bars_since_entry >= hold_bars
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_since_entry = 0
            continue

        if candidate[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr[i]
            bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s