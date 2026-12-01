import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ret_k": (0.3, 3.0, "float"),
    "vol_k": (1.0, 4.0, "float"),
    "absorb_frac": (0.35, 0.85, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, ret_k, vol_k, absorb_frac, hold_max):
    """
    Valores continuos intermedios usados para construir la señal de
    liquidación forzada de margen en xtiusd 4h.
    Todo se calcula con datos hasta la barra actual (sin shift negativo,
    sin bfill, sin estadísticos sobre la serie completa).
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range / ATR clásico (Wilder simplificado con media móvil simple)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Retorno acumulado (en precio) de las dos últimas barras cerradas.
    # Positivo cuando el precio cayó de close[i-2] a close[i].
    price_drop_2 = close.shift(2) - close

    # Volumen de tics vs. su media de las atr_n barras PREVIAS (excluye la
    # barra actual para no diluir el pico con su propio valor).
    vol_ma = volume.shift(1).rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = volume / vol_ma

    # Absorción: dónde cerró la barra dentro de su propio rango [0,1].
    rng = (high - low).replace(0, np.nan)
    absorption = (close - low) / rng

    # Barras bajistas (cierre por debajo de la apertura)
    down_bar = (close < open_).astype(float)
    two_down = down_bar * down_bar.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["price_drop_2"] = price_drop_2
    out["drop_threshold"] = ret_k * atr
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["absorption"] = absorption
    out["two_down"] = two_down

    setup_raw = (
        (two_down > 0)
        & (price_drop_2 > ret_k * atr)
        & (vol_ratio > vol_k)
        & (absorption >= absorb_frac)
    )
    out["setup_raw"] = setup_raw.astype(float)
    return out


def generate_signals(df, atr_n, ret_k, vol_k, absorb_frac, hold_max):
    """
    Barra i-1 = barra señal (dos bajistas + expansión de tics + absorción).
    Entrada en la apertura de la barra i (siguiente barra).
    Salida cuando el cierre supera el máximo de la barra señal (objetivo),
    cuando el cierre cae por debajo de su mínimo (stop), o tras hold_max
    barras en posición (salida por tiempo). Solo una posición a la vez.
    """
    ind = indicators(df, atr_n, ret_k, vol_k, absorb_frac, hold_max)
    setup = ind["setup_raw"].fillna(0.0).astype(bool).to_numpy()

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    signal_high = np.nan
    signal_low = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            hit_target = close[i] > signal_high
            hit_stop = close[i] < signal_low
            hit_time = bars_in_pos >= hold_max
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                signal_high = np.nan
                signal_low = np.nan
                bars_in_pos = 0
        else:
            if i >= 1 and setup[i - 1]:
                entries[i] = True
                in_position = True
                signal_high = high[i - 1]
                signal_low = low[i - 1]
                bars_in_pos = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s