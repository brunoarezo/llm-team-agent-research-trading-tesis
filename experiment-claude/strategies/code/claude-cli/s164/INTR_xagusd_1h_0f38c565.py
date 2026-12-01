import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "window_bars": (2, 10, "int"),
    "weak_atr": (0.2, 2.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
}

# Duracion aproximada (en barras de 1h) de la sesion asiatica previa a la
# ventana de traspaso. Es una constante estructural, no un parametro libre.
_ASIAN_SESSION_BARS = 8


def indicators(df, entry_hour, window_bars, weak_atr, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    entry_hour_mod = int(entry_hour) % 24
    hour = pd.Series(df.index.hour, index=df.index)
    is_entry_hour = hour == entry_hour_mod

    # Movimiento ABSOLUTO de precio desde el cierre de la sesion asiatica
    # (mismas unidades que ATR, para poder compararlos directamente).
    close_ref = close.shift(_ASIAN_SESSION_BARS)
    asian_change = close - close_ref

    weak_threshold = weak_atr * atr

    # Mediana de volumen de las 20 ocurrencias PREVIAS de la misma hora
    # (shift(1) evita incluir la barra actual en su propia mediana).
    vol_subset = volume[is_entry_hour]
    vol_median_hour = vol_subset.rolling(20, min_periods=5).median().shift(1)
    vol_median_hour = vol_median_hour.reindex(df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "asian_change": asian_change,
            "weak_threshold": weak_threshold,
            "vol_median_hour": vol_median_hour,
            "is_entry_hour": is_entry_hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, window_bars, weak_atr, stop_atr):
    ind = indicators(df, entry_hour, window_bars, weak_atr, stop_atr)

    is_entry_hour = ind["is_entry_hour"] > 0.5

    weakness = (ind["asian_change"] < 0) & (ind["asian_change"].abs() > ind["weak_threshold"])
    thin_volume = df["volume"] < ind["vol_median_hour"]

    entries = (is_entry_hour & weakness & thin_volume).fillna(False).astype(bool)

    window_bars_int = int(window_bars)

    # Salida programada: cierre fijo por calendario, window_bars_int barras
    # despues de la entrada (usa solo el pasado: entries desplazada hacia
    # adelante en el tiempo).
    scheduled_exit = entries.shift(window_bars_int).fillna(False)

    # Precio y ATR de la entrada, propagados hacia adelante solo mientras
    # dura la ventana de la operacion (forward-fill, no usa datos futuros).
    entry_price = df["close"].where(entries).ffill(limit=window_bars_int)
    entry_atr = ind["atr"].where(entries).ffill(limit=window_bars_int)
    stop_price = entry_price - stop_atr * entry_atr

    stop_hit = (df["low"] <= stop_price) & entry_price.notna() & (~entries)

    exits = (scheduled_exit | stop_hit).fillna(False).astype(bool)

    return entries, exits