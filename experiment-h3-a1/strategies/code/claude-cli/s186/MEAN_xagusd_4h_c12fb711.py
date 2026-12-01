import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_rango": (1.0, 3.0, "float"),
    "sma_n": (5, 50, "int"),
    "vol_n": (10, 80, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, k_rango, sma_n, vol_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # ATR conocido en t-1, disponible para evaluar la barra t sin usar futuro
    atr_prev = atr.shift(1)

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()

    bar_range = high - low
    # posición del cierre dentro del rango de la barra (0 = low, 1 = high)
    close_pos = (close - low) / bar_range.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["sma"] = sma
    out["vol_median"] = vol_median
    out["bar_range"] = bar_range
    out["close_pos"] = close_pos
    return out


def generate_signals(df, atr_n, k_rango, sma_n, vol_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, atr_n, k_rango, sma_n, vol_n, hold_max)

    rango_grande = ind["bar_range"] > (k_rango * ind["atr_prev"])
    cierre_alto = ind["close_pos"] > 0.66
    descuento = close < ind["sma"]
    vol_alto = volume > ind["vol_median"]

    setup = rango_grande & cierre_alto & descuento & vol_alto
    setup = setup.fillna(False)

    # la entrada se ejecuta en la apertura de la barra siguiente al cierre de la señal
    entries = setup.shift(1).fillna(False)

    # cruce de close por encima de la SMA (usa solo datos hasta t)
    cross_up = (close > ind["sma"]) & (close.shift(1) <= ind["sma"].shift(1))
    cross_up = cross_up.fillna(False)

    # conteo de barras desde la última entrada, sin usar información futura
    pos_id = entries.cumsum()
    bars_since_entry = pd.Series(
        np.arange(len(df)), index=df.index
    ) - pos_id.map(
        lambda g: np.nan
    )  # placeholder, reemplazado abajo
    # cálculo correcto de barras transcurridas desde la última entrada dentro de cada grupo
    group_start = entries.cumsum()
    bars_since_entry = df.groupby(group_start).cumcount()
    bars_since_entry = pd.Series(bars_since_entry.values, index=df.index)
    en_posicion = group_start > 0

    exit_time = en_posicion & (bars_since_entry >= hold_max)

    exits = (cross_up | exit_time) & en_posicion
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits