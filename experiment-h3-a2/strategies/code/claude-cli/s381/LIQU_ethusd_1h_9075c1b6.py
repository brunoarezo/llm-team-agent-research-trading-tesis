import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barrido": (5, 30, "int"),
    "n_vol": (10, 60, "int"),
    "k_vol": (1.2, 3.5, "float"),
    "n_atr": (5, 30, "int"),
    "m_atr": (0.5, 3.0, "float"),
}

HOLD_MAX = 24  # barras máximas en posición (fijo, no es parámetro libre de señal)


def indicators(df, n_barrido, n_vol, k_vol, n_atr, m_atr):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    # Mínimo de las n_barrido barras previas (sin incluir la actual)
    min_prev = low.shift(1).rolling(window=n_barrido, min_periods=n_barrido).min()

    # Posición del cierre dentro del rango de la propia barra
    rango = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango

    # Media de volumen de tics de las n_vol barras previas (sin incluir la actual)
    vol_media_prev = volume.shift(1).rolling(window=n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / vol_media_prev

    # ATR(n_atr) usando solo datos pasados hasta la barra actual (TR incluye cierre previo)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["min_prev"] = min_prev
    out["pos_cierre"] = pos_cierre
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["barrido"] = (low < min_prev) & (close > min_prev)
    out["recuperacion_alta"] = pos_cierre >= (2.0 / 3.0)
    out["cascada_vol"] = vol_ratio >= k_vol
    return out


def generate_signals(df, n_barrido, n_vol, k_vol, n_atr, m_atr):
    ind = indicators(df, n_barrido, n_vol, k_vol, n_atr, m_atr)

    entradas = (
        ind["barrido"].fillna(False)
        & ind["recuperacion_alta"].fillna(False)
        & ind["cascada_vol"].fillna(False)
    )

    high = df["high"]
    low = df["low"]
    close = df["close"]
    atr = ind["atr"]

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    bars_in_trade = 0
    in_position = False

    entradas_arr = entradas.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            objetivo = entry_high + m_atr * entry_atr if not np.isnan(entry_atr) else np.nan
            condicion_objetivo = (not np.isnan(objetivo)) and (close_arr[i] > objetivo)
            condicion_invalidacion = close_arr[i] < entry_low
            condicion_tiempo = bars_in_trade >= HOLD_MAX

            if condicion_objetivo or condicion_invalidacion or condicion_tiempo:
                salidas_arr[i] = True
                in_position = False
                bars_in_trade = 0

        if (not in_position) and entradas_arr[i]:
            in_position = True
            entry_idx = i
            entry_high = high_arr[i]
            entry_low = low_arr[i]
            entry_atr = atr_arr[i]
            bars_in_trade = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas