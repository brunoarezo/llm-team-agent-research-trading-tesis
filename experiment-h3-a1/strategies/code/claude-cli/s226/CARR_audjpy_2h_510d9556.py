import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (5, 35, "int"),
    "k_rango": (0.5, 2.5, "float"),
    "hold_bars": (1, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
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


def indicators(df, sma_n, k_rango, hold_bars, stop_atr):
    sma = df["close"].rolling(sma_n, min_periods=sma_n).mean()
    tr = _true_range(df)
    # Ventana fija de 20 barras para el ATR y para la media del rango
    # verdadero (no es un parámetro libre: forma parte de la tesis, no
    # de la calibración).
    atr20 = tr.rolling(20, min_periods=20).mean()

    # Corte diario fijo y determinista: para barras de 2h ancladas al
    # reloj (00,02,...,22h), la última barra completa del día de
    # calendario del broker es siempre la que cierra a las 22h. Es un
    # atributo del propio índice de tiempo, no un dato de precio futuro
    # ni una hora libre a optimizar.
    is_session_close = pd.Series(
        (df.index.hour == 22).astype(int), index=df.index
    )

    range_ratio = tr / atr20
    price_over_sma = df["close"] - sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["true_range"] = tr
    out["atr20"] = atr20
    out["range_ratio"] = range_ratio
    out["price_over_sma"] = price_over_sma
    out["is_session_close"] = is_session_close
    return out


def generate_signals(df, sma_n, k_rango, hold_bars, stop_atr):
    ind = indicators(df, sma_n, k_rango, hold_bars, stop_atr)

    close = df["close"]
    low = df["low"]

    session_close = ind["is_session_close"] == 1
    # El carry se cobra mientras el cruce no esté en descarga.
    trend_ok = close > ind["sma"]
    # Se descartan las jornadas de pánico de yen: rango verdadero
    # excesivo frente a su propia media reciente.
    calm_ok = ind["true_range"] < (k_rango * ind["atr20"])

    entry_condition = (
        session_close
        & trend_ok
        & calm_ok
        & ind["sma"].notna()
        & ind["atr20"].notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_condition.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = ind["atr20"].to_numpy()

    in_position = False
    bars_held = 0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_stop = close_arr[i] < stop_level
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
                bars_held = 0
                stop_level = -np.inf
            continue

        if entry_cond_arr[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            # Stop fijado en la propia barra de entrada, con datos
            # conocidos en el momento de entrar (sin información futura).
            stop_level = low_arr[i] - stop_atr * atr_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits