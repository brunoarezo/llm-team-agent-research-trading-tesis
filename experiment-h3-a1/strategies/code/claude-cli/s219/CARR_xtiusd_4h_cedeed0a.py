import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_periodo": (10, 50, "int"),    # ventana (en barras de 4h) para pendiente, media y ATR
    "k_atr": (1.0, 4.0, "float"),    # multiplo de ATR para el stop de proteccion
    "hold_max": (60, 400, "int"),    # maximo de barras de 4h en la operacion (salida forzosa)
}


def indicators(df, n_periodo, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_close = np.log(close)

    # Pendiente de la regresion lineal de log(precio) sobre las ultimas n_periodo
    # barras cerradas (ventana causal: termina en la barra actual).
    def _slope(y):
        x = np.arange(len(y))
        return np.polyfit(x, y, 1)[0]

    slope = log_close.rolling(window=n_periodo, min_periods=n_periodo).apply(
        _slope, raw=True
    )

    mean_price = close.rolling(window=n_periodo, min_periods=n_periodo).mean()
    price_vs_mean = close - mean_price

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_periodo, min_periods=n_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["slope"] = slope
    out["mean_price"] = mean_price
    out["price_vs_mean"] = price_vs_mean
    out["atr"] = atr
    return out


def generate_signals(df, n_periodo, k_atr, hold_max):
    ind = indicators(df, n_periodo, k_atr, hold_max)
    slope = ind["slope"]
    price_vs_mean = ind["price_vs_mean"]
    atr = ind["atr"]
    close = df["close"]

    # Marca causal de "primera barra vista de la semana": compara cada barra
    # solo con la anterior (shift(1), datos pasados), nunca con la siguiente.
    iso = df.index.isocalendar()
    week_key = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
    is_new_week = week_key.ne(week_key.shift(1))
    if len(is_new_week) > 0:
        is_new_week.iloc[0] = True

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    atr_at_entry = np.nan
    bars_held = 0

    for i in range(n):
        slope_i = slope.iloc[i]
        atr_i = atr.iloc[i]
        close_i = close.iloc[i]
        above_mean_i = price_vs_mean.iloc[i] > 0
        new_week_i = bool(is_new_week.iloc[i])
        valid_i = not (pd.isna(slope_i) or pd.isna(atr_i) or pd.isna(close_i))

        if in_position:
            bars_held += 1
            exit_now = False

            # Revision semanal: si la pendiente ya no es positiva, se sale.
            if new_week_i and valid_i and not (slope_i > 0):
                exit_now = True

            # Stop de proteccion sobre el ATR congelado en la entrada.
            stop_price = entry_price - k_atr * atr_at_entry
            if not pd.isna(stop_price) and close_i <= stop_price:
                exit_now = True

            # Salida forzosa por duracion maxima.
            if bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                atr_at_entry = np.nan
                bars_held = 0
        else:
            if new_week_i and valid_i and slope_i > 0 and above_mean_i:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_i
                atr_at_entry = atr_i
                bars_held = 0

    return entries, exits