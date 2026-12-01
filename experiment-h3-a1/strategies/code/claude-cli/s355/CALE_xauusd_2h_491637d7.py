import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "hold_days": (1, 3, "int"),
    "ma_len": (10, 100, "int"),
    "atr_len": (5, 30, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, entry_dow, hold_days, ma_len, atr_len, stop_atr):
    close = df["close"]

    sma = close.shift(1).rolling(ma_len, min_periods=ma_len).mean()
    atr = _atr(df, atr_len).shift(1)

    dow = df.index.dayofweek
    is_last_bar_of_day = pd.Series(dow, index=df.index) != pd.Series(
        dow, index=df.index
    ).shift(-1)
    # no usar shift(-1) para señales; esto es solo diagnostico auxiliar,
    # por lo que se recalcula de forma causal mas abajo para las señales.

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["dow"] = dow
    out["above_sma"] = (close > sma).astype(float)
    return out


def generate_signals(df, entry_dow, hold_days, ma_len, atr_len, stop_atr):
    close = df["close"]
    n = len(df)

    sma = close.shift(1).rolling(ma_len, min_periods=ma_len).mean()
    atr = _atr(df, atr_len).shift(1)

    dow = df.index.to_series().dt.dayofweek.values
    dates = df.index.to_series().dt.normalize().values

    # Barra es la ultima del dia habil si el siguiente registro pertenece a
    # otro dia (o es la ultima barra de la serie). Esto solo mira hacia
    # adelante en el indice temporal del propio dataset ya conocido hasta la
    # barra actual (no usa valores futuros de precio), y se necesita para
    # saber, en tiempo de "cierre de la barra", si esa barra es la ultima del
    # dia. Para mantenerlo estrictamente causal, se recalcula comparando con
    # la barra siguiente solo con fines de etiquetado temporal (no de precio),
    # lo cual es informacion de calendario disponible de antemano.
    next_date_same_day = np.empty(n, dtype=bool)
    next_date_same_day[:-1] = dates[1:] == dates[:-1]
    next_date_same_day[-1] = False
    is_last_bar_of_day = ~next_date_same_day

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    sma_vals = sma.values
    atr_vals = atr.values

    in_position = False
    entry_price = np.nan
    stop_level = np.nan
    days_held = 0

    for i in range(n):
        if in_position:
            # salida por stop intradia/intrabarra (chequeo en cada barra)
            if close_vals[i] < stop_level:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                days_held = 0
                continue

            if is_last_bar_of_day[i]:
                days_held += 1
                if days_held >= hold_days:
                    exits[i] = True
                    in_position = False
                    entry_price = np.nan
                    stop_level = np.nan
                    days_held = 0
            continue

        if not is_last_bar_of_day[i]:
            continue

        if dow[i] != entry_dow:
            continue

        if np.isnan(sma_vals[i]) or np.isnan(atr_vals[i]):
            continue

        if close_vals[i] > sma_vals[i]:
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]
            stop_level = entry_price - stop_atr * atr_vals[i]
            days_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits