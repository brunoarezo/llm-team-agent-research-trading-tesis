import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Compra del cierre débil de la sesión americana en sp500
# --------------------------------------------------------------------------
# Supuestos de calendario (fijos, no son parámetros libres):
#   - El índice temporal está en hora de mercado (ET) y cada timestamp marca
#     el INICIO de la barra de 30 min.
#   - La sesión de contado NYSE va de 09:30 a 16:00 ET, por lo que la última
#     barra de la sesión es la que arranca a las 15:30 (cubre 15:30-16:00).
#   - ATR(14) es fijo, tal como lo especifica la idea ("ATR(14) de 30min").
#
# Para no violar nunca la regla de "no mirar al futuro" NO se usa shift(-1)
# ni se detecta el fin de sesión comparando con la fila siguiente: el cierre
# de sesión se identifica por la hora de reloj de la propia barra (dato ya
# conocido en el instante en que la barra cierra).
#
# stop_atr se fusiona con umbral_atr: el mismo múltiplo de ATR que define qué
# tan brusca debe ser la caída de cierre para considerarla "desequilibrio
# forzado" se reutiliza como distancia del stop de protección. Esto respeta
# el límite de 5 parámetros libres sin perder la lógica de la idea (mover
# umbral_atr cambia tanto la entrada como la salida por stop).

SESSION_LAST_BAR_HOUR = 15
SESSION_LAST_BAR_MINUTE = 30
ATR_PERIOD = 14

PARAM_SPACE = {
    "cierre_bars": (1, 8, "int"),
    "umbral_atr": (0.3, 3.0, "float"),
    "ma_n": (10, 120, "int"),
    "vol_min": (0.5, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()


def _is_last_bar_of_session(df):
    idx = df.index
    return pd.Series(
        (idx.hour == SESSION_LAST_BAR_HOUR) & (idx.minute == SESSION_LAST_BAR_MINUTE),
        index=df.index,
    )


def indicators(df, cierre_bars, umbral_atr, ma_n, vol_min, hold_bars):
    atr14 = _atr14(df)
    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    # Movimiento de precio (en puntos, mismas unidades que ATR) del tramo
    # final de cierre_bars barras que terminan en la barra actual.
    price_change_tramo = df["close"] - df["close"].shift(cierre_bars)

    # Actividad (volumen/tics) media del tramo final.
    vol_tramo_mean = df["volume"].rolling(cierre_bars, min_periods=cierre_bars).mean()

    # Actividad media de la sesión hasta la barra actual (expanding, causal:
    # solo usa barras del mismo día ya cerradas hasta el momento presente).
    session_key = df.index.date
    vol_session_mean = df.groupby(session_key)["volume"].transform(
        lambda s: s.expanding().mean()
    )

    is_last_bar = _is_last_bar_of_session(df)
    umbral_precio = -umbral_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["ma_n"] = ma
    out["price_change_tramo"] = price_change_tramo
    out["umbral_precio_negativo"] = umbral_precio
    out["vol_tramo_mean"] = vol_tramo_mean
    out["vol_session_mean"] = vol_session_mean
    out["vol_ratio"] = vol_tramo_mean / vol_session_mean
    out["is_last_bar"] = is_last_bar.astype(int)
    return out


def generate_signals(df, cierre_bars, umbral_atr, ma_n, vol_min, hold_bars):
    ind = indicators(df, cierre_bars, umbral_atr, ma_n, vol_min, hold_bars)

    is_last_bar = ind["is_last_bar"].astype(bool)
    cond_debilidad = ind["price_change_tramo"] < ind["umbral_precio_negativo"]
    cond_regimen = df["close"] > ind["ma_n"]
    cond_actividad = ind["vol_tramo_mean"] > (vol_min * ind["vol_session_mean"])

    entry_raw = (
        is_last_bar
        & cond_debilidad
        & cond_regimen
        & cond_actividad
    ).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    atr = ind["atr14"].to_numpy()
    entry_raw_arr = entry_raw.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr_val = 0.0
    bars_in_pos = 0
    stop_mult = umbral_atr  # reutiliza umbral_atr como stop_atr

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            stop_level = entry_price - stop_mult * entry_atr_val
            hit_stop = close[i] < stop_level
            time_exit = bars_in_pos >= hold_bars
            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
        else:
            if entry_raw_arr[i] and not np.isnan(atr[i]):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr_val = atr[i]
                bars_in_pos = 0

    # Si el histórico termina con una posición abierta, se cierra en la
    # última barra disponible para no dejar la señal "colgada".
    if in_position:
        exits[-1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s