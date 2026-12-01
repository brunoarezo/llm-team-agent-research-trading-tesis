import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 10, "int"),
    "urg_min": (0.3, 0.95, "float"),
    "hold": (4, 16, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, k, urg_min, hold):
    close = df["close"]
    tr = _true_range(df)

    # ATR20 calculado sobre las 20 barras que terminan en t-k (estrictamente
    # anteriores a la ventana de k barras que termina en t), sin usar
    # información futura: atr_raw[t-k] = media de tr en (t-k-19 .. t-k).
    atr_raw = tr.rolling(window=20, min_periods=20).mean()
    atr20 = atr_raw.shift(k)

    # camino = suma de rangos verdaderos de las k barras que terminan en t.
    camino = tr.rolling(window=k, min_periods=k).sum()

    # concesion = close[t-k] - close[t]
    close_tk = close.shift(k)
    concesion = close_tk - close

    with np.errstate(divide="ignore", invalid="ignore"):
        urgencia = concesion / camino
    urgencia = urgencia.replace([np.inf, -np.inf], np.nan)

    piso = 0.8 * atr20

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["camino"] = camino
    out["concesion"] = concesion
    out["urgencia"] = urgencia
    out["piso"] = piso
    return out


def generate_signals(df, k, urg_min, hold):
    ind = indicators(df, k, urg_min, hold)

    atr20 = ind["atr20"]
    concesion = ind["concesion"]
    urgencia = ind["urgencia"]
    piso = ind["piso"]

    cond_magnitud = concesion >= piso
    cond_urgencia = urgencia >= urg_min

    valid = atr20.notna() & concesion.notna() & urgencia.notna()

    señal_t = valid & cond_magnitud & cond_urgencia

    # Entrada en la apertura de la barra siguiente a t -> shift(1)
    entries = señal_t.shift(1).fillna(False).astype(bool)

    n = len(df)
    close = df["close"].values
    entries_arr = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    entry_price = None
    entry_atr = None
    bars_in_trade = 0
    in_position = False

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_hit = False
            if entry_atr is not None and not np.isnan(entry_atr):
                stop_level = entry_price - 2.0 * entry_atr
                if close[i] < stop_level:
                    stop_hit = True
            hold_hit = bars_in_trade >= hold

            if stop_hit or hold_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = None
                entry_atr = None
                bars_in_trade = 0

        if entries_arr[i] and not in_position:
            # La entrada se ejecuta en la apertura de esta barra.
            entry_price = df["open"].values[i]
            # ATR correspondiente a la señal que generó esta entrada (de t-1,
            # pues la entrada se decidió en la barra anterior).
            entry_atr = atr20.values[i - 1] if i - 1 >= 0 else np.nan
            bars_in_trade = 0
            in_position = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits