import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_cierre": (2, 10, "int"),
    "hold_bars": (5, 60, "int"),
    "umbral_recuperacion": (0.5, 4.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (5, 30, "int"),
}


def indicators(df, n_barras_cierre, hold_bars, umbral_recuperacion, stop_atr, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Identificador de semana ISO (año*100 + semana), solo depende del timestamp
    # de cada barra, dato conocido en el momento en que esa barra abre.
    iso = df.index.isocalendar()
    week_id = pd.Series(
        iso["year"].values.astype(int) * 100 + iso["week"].values.astype(int),
        index=df.index,
    )
    # "Primera barra de la semana" se detecta comparando el id de semana actual
    # con el de la barra ANTERIOR (ya cerrada): no requiere conocer barras futuras.
    is_new_week = (week_id != week_id.shift(1)) & week_id.shift(1).notna()

    # Todo lo que sigue usa exclusivamente shift(1) en adelante, es decir,
    # barras ya cerradas antes de la barra actual.
    close_prev = close.shift(1)
    close_ref = close.shift(1 + n_barras_cierre)
    ret_window = close_prev / close_ref - 1

    high_window = high.shift(1).rolling(n_barras_cierre, min_periods=n_barras_cierre).max()
    low_window = low.shift(1).rolling(n_barras_cierre, min_periods=n_barras_cierre).min()
    rng = (high_window - low_window).replace(0, np.nan)
    close_pos = (close_prev - low_window) / rng

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["week_id"] = week_id.astype(float)
    out["is_new_week"] = is_new_week.astype(float)
    out["ret_window"] = ret_window
    out["close_pos"] = close_pos
    return out


def generate_signals(df, n_barras_cierre, hold_bars, umbral_recuperacion, stop_atr, atr_period):
    ind = indicators(df, n_barras_cierre, hold_bars, umbral_recuperacion, stop_atr, atr_period)

    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    atr_vals = ind["atr"].values

    setup = (
        ind["is_new_week"].fillna(0).astype(bool)
        & (ind["ret_window"] < 0)
        & (ind["close_pos"] <= (1.0 / 3.0))
    ).values

    n = len(df)
    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if not np.isnan(entry_atr) and entry_atr > 0:
                if (high[i] - entry_price) >= umbral_recuperacion * entry_atr:
                    exit_now = True
                elif (entry_price - low[i]) >= stop_atr * entry_atr:
                    exit_now = True
            if bars_held >= hold_bars:
                exit_now = True

            if exit_now:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            # ATR de referencia calculado con la barra anterior (ya cerrada),
            # nunca con la propia barra de entrada.
            atr_ref = atr_vals[i - 1] if i > 0 else np.nan
            if setup[i] and not np.isnan(atr_ref):
                entries.iat[i] = True
                in_position = True
                entry_price = open_[i]
                entry_atr = atr_ref
                bars_held = 0

    return entries, exits