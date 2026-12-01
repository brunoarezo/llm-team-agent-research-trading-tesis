import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ubicacion_max": (0.15, 0.55, "float"),
    "rango_mult": (0.8, 2.0, "float"),
    "hold_bars": (2, 4, "int"),
    "lookback_sesiones": (10, 40, "int"),
}


def _first_bar_of_session_mask(df):
    dates = df.index.normalize()
    is_new_day = dates != pd.Series(dates, index=df.index).shift(1)
    is_new_day.iloc[0] = True
    return is_new_day


def indicators(df, ubicacion_max, rango_mult, hold_bars, lookback_sesiones):
    eps = 1e-9
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    ubicacion = (close - low) / (rng + eps)
    prev_close = close.shift(1)

    is_first_bar = _first_bar_of_session_mask(df)

    # Rango de la primera barra de cada sesion, propagado hacia adelante
    # dentro de la sesion (solo para referencia continua, sin mirar futuro).
    first_bar_rng = rng.where(is_first_bar)
    first_bar_rng_ffill = first_bar_rng.ffill()

    # Mediana movil (causal) del rango de las primeras barras de las
    # ultimas `lookback_sesiones` sesiones, calculada solo sobre los
    # valores observados en primeras barras.
    first_bar_rng_series = first_bar_rng.dropna()
    median_first_bar_rng = first_bar_rng_series.rolling(
        window=lookback_sesiones, min_periods=max(3, lookback_sesiones // 4)
    ).median()
    median_first_bar_rng_full = median_first_bar_rng.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["rango_barra"] = rng
    out["ubicacion_cierre"] = ubicacion
    out["close_menor_open"] = (close < open_).astype(float)
    out["close_menor_prev_close"] = (close < prev_close).astype(float)
    out["es_primera_barra"] = is_first_bar.astype(float)
    out["mediana_rango_primera_barra"] = median_first_bar_rng_full
    out["rango_vs_mediana"] = rng / (median_first_bar_rng_full + eps)

    return out


def generate_signals(df, ubicacion_max, rango_mult, hold_bars, lookback_sesiones):
    eps = 1e-9
    ind = indicators(df, ubicacion_max, rango_mult, hold_bars, lookback_sesiones)

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    is_first_bar = ind["es_primera_barra"] > 0.5

    condicion_senal = (
        is_first_bar
        & (close < open_)
        & (ind["ubicacion_cierre"] < ubicacion_max)
        & (ind["rango_barra"] > rango_mult * ind["mediana_rango_primera_barra"])
        & ind["mediana_rango_primera_barra"].notna()
    )

    # La entrada se ejecuta en la apertura de la barra SIGUIENTE a la senal.
    entries = condicion_senal.shift(1).fillna(False).astype(bool)

    n = len(df)
    dates = df.index.normalize()
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.where(entries.values)[0]

    for entry_pos in entry_idx_positions:
        signal_pos = entry_pos - 1
        if signal_pos < 0:
            continue
        signal_high = high.iloc[signal_pos]
        session_date = dates[entry_pos]

        exit_pos = None
        # Buscar salida anticipada, fin de sesion o hold_bars, lo que ocurra antes.
        for offset in range(0, hold_bars + 1):
            pos = entry_pos + offset
            if pos >= n:
                exit_pos = min(entry_pos + hold_bars, n - 1)
                break
            # Fin de sesion: la barra en `pos` pertenece a otra sesion.
            if dates[pos] != session_date:
                exit_pos = pos - 1 if pos - 1 >= entry_pos else entry_pos
                break
            # Salida anticipada por ruptura del high de la barra de senal.
            if offset >= 1 and close.iloc[pos] > signal_high:
                exit_pos = pos
                break
            if offset == hold_bars:
                exit_pos = pos
                break

        if exit_pos is None:
            exit_pos = min(entry_pos + hold_bars, n - 1)

        exit_pos = max(exit_pos, entry_pos)
        exits.iloc[exit_pos] = True

    return entries, exits