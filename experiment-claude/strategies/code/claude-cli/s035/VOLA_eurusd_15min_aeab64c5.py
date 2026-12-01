import pandas as pd
import numpy as np

# PARAM_SPACE:
#   N        -> ventana (barras de 15min) para rango, ATR y media móvil de referencia
#   k        -> múltiplo de ATR que define una extensión a la baja anómala
#   v_mult   -> múltiplo de la mediana de volumen (ticks) de 20 barras que confirma impulso
#   stop_atr -> múltiplo de ATR bajo el precio de entrada para el stop de protección
PARAM_SPACE = {
    "N": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "v_mult": (1.0, 4.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, N, k, v_mult, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True Range y ATR(N) — solo usa la barra actual y datos pasados.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(N).mean()

    # Rango reciente (descriptivo): máximo-mínimo de las últimas N barras (incluye la actual,
    # ya conocida en el cierre de barra, sin usar datos futuros).
    range_recent = high.rolling(N).max() - low.rolling(N).min()

    # Mínimo de las N barras PREVIAS (excluye la barra actual) para medir extensión anómala.
    low_min_prev = low.shift(1).rolling(N).min()

    # Extensión a la baja respecto al mínimo previo, normalizada por ATR.
    extension_atr = (low_min_prev - close) / atr

    # Mediana de volumen de las 20 barras PREVIAS (excluye la actual) y ratio de la barra actual.
    vol_median_prev = volume.shift(1).rolling(20).median()
    vol_ratio = volume / vol_median_prev

    # Media móvil de N barras usada como objetivo de recuperación para la salida.
    ma = close.rolling(N).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    asian_window = ((hour >= 0) & (hour < 6)).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "range_recent": range_recent,
            "low_min_prev": low_min_prev,
            "extension_atr": extension_atr,
            "vol_median_prev": vol_median_prev,
            "vol_ratio": vol_ratio,
            "ma": ma,
            "asian_window": asian_window,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, k, v_mult, stop_atr):
    ind = indicators(df, N, k, v_mult, stop_atr)

    atr = ind["atr"]
    ma = ind["ma"]
    low_min_prev = ind["low_min_prev"]
    vol_ratio = ind["vol_ratio"]

    hour = pd.Series(df.index.hour, index=df.index)
    asian = (hour >= 0) & (hour < 6)

    valid = atr.notna() & low_min_prev.notna() & vol_ratio.notna() & ma.notna()

    extension_cond = df["close"] < (low_min_prev - k * atr)
    volume_cond = vol_ratio >= v_mult

    raw_entry = (asian & extension_cond & volume_cond & valid).to_numpy()

    close = df["close"].to_numpy()
    ma_vals = ma.to_numpy()
    atr_vals = atr.to_numpy()
    asian_vals = asian.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            exit_now = False

            # Salida 1: el precio recupera la media móvil de N barras.
            if not np.isnan(ma_vals[i]) and close[i] >= ma_vals[i]:
                exit_now = True

            # Salida 2: termina la ventana asiática (cerrar antes de la apertura de Londres).
            if not asian_vals[i]:
                exit_now = True

            # Salida 3: stop de protección por debajo de la entrada.
            if not np.isnan(entry_atr) and close[i] <= entry_price - stop_atr * entry_atr:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits