import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "rec_min": (0.3, 0.7, "float"),
    "k_vol": (1.0, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_atr, k_rango, rec_min, k_vol, hold_max):
    rango = df["high"] - df["low"]
    # promedios de referencia calculados SOLO con barras pasadas (shift(1))
    # para no contaminar la media con la propia barra que se evalúa.
    avg_rango = rango.rolling(n_atr).mean().shift(1)
    avg_vol = df["volume"].rolling(n_atr).mean().shift(1)

    rango_seguro = rango.replace(0.0, np.nan)
    rec = (df["close"] - df["low"]) / rango_seguro

    ma_close = df["close"].rolling(n_atr).mean()

    out = pd.DataFrame(
        {
            "rango": rango,
            "avg_rango": avg_rango,
            "avg_vol": avg_vol,
            "rec": rec,
            "ma_close": ma_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_rango, rec_min, k_vol, hold_max):
    ind = indicators(df, n_atr, k_rango, rec_min, k_vol, hold_max)

    bajista = df["close"] < df["open"]
    rango_expandido = ind["rango"] > (k_rango * ind["avg_rango"])
    cierre_recuperado = ind["rec"] >= rec_min
    vol_expandido = df["volume"] > (k_vol * ind["avg_vol"])

    baseline_lista = ind["avg_rango"].notna() & ind["avg_vol"].notna() & ind["rango"].notna() & ind["rec"].notna()

    signal_bar = bajista & rango_expandido & cierre_recuperado & vol_expandido & baseline_lista
    signal_bar = signal_bar.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    ma_vals = ind["ma_close"].to_numpy()
    signal_vals = signal_bar.to_numpy()

    in_position = False
    invalidation_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if not np.isnan(ma_vals[i]) and close[i] > ma_vals[i]:
                exit_now = True
            if bars_held >= hold_max:
                exit_now = True
            if close[i] < invalidation_level:
                exit_now = True

            if exit_now:
                exits.iat[i] = True
                in_position = False
                invalidation_level = np.nan
        else:
            # la señal se confirma con la barra ANTERIOR ya cerrada;
            # la entrada se ejecuta en la apertura de la barra actual.
            if i > 0 and signal_vals[i - 1]:
                entries.iat[i] = True
                in_position = True
                invalidation_level = low[i - 1]
                bars_held = 0

    return entries.astype(bool), exits.astype(bool)