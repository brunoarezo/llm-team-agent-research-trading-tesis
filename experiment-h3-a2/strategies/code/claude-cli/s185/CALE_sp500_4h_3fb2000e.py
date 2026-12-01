import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "ma_n": (50, 300, "int"),
    "min_caida": (0.3, 2.5, "float"),
    "take_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _week_boundary_flags(df):
    # Marca la ULTIMA barra de 4h de cada viernes y de cada lunes usando
    # solo aritmetica de calendario sobre el propio timestamp de la barra
    # (no depende de ver filas futuras: no es lookahead).
    idx = df.index
    next_slot = idx + pd.Timedelta(hours=4)
    is_friday_close = (idx.dayofweek == 4) & (next_slot.dayofweek == 5)
    is_monday_close = (idx.dayofweek == 0) & (next_slot.dayofweek == 1)
    return pd.Series(is_friday_close, index=idx), pd.Series(is_monday_close, index=idx)


def indicators(df, atr_n, ma_n, min_caida, take_atr):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    ma_larga = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    # apertura del dia en curso, conocida desde la primera barra de ese dia
    # en adelante (no usa informacion posterior a la barra actual)
    day_first_open = df.groupby(df.index.normalize())["open"].transform("first")
    caida_precio = day_first_open - df["close"]
    caida_en_atr = caida_precio / atr

    is_friday_close, is_monday_close = _week_boundary_flags(df)

    umbral_caida = min_caida * atr
    umbral_recuperacion = take_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma_larga"] = ma_larga
    out["day_first_open"] = day_first_open
    out["caida_precio"] = caida_precio
    out["caida_en_atr"] = caida_en_atr
    out["umbral_caida_precio"] = umbral_caida
    out["umbral_recuperacion_precio"] = umbral_recuperacion
    out["is_friday_close_bar"] = is_friday_close.astype(int)
    out["is_monday_close_bar"] = is_monday_close.astype(int)
    out["regimen_alcista"] = (df["close"] > ma_larga).astype(int)
    return out


def generate_signals(df, atr_n, ma_n, min_caida, take_atr):
    ind = indicators(df, atr_n, ma_n, min_caida, take_atr)

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    ma_larga = ind["ma_larga"].to_numpy()
    caida_precio = ind["caida_precio"].to_numpy()
    is_friday_close = ind["is_friday_close_bar"].to_numpy().astype(bool)
    is_monday_close = ind["is_monday_close_bar"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if (
                is_friday_close[i]
                and not np.isnan(atr[i])
                and not np.isnan(ma_larga[i])
                and caida_precio[i] > min_caida * atr[i]
                and close[i] > ma_larga[i]
            ):
                entries[i] = True
                in_position = True
                entry_price = close[i]
        else:
            recuperado = False
            if not np.isnan(atr[i]):
                recuperado = (close[i] - entry_price) >= take_atr * atr[i]

            if is_monday_close[i] or recuperado:
                exits[i] = True
                in_position = False
                entry_price = np.nan

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas