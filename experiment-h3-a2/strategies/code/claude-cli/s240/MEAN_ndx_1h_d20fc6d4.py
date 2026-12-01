import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barrido": (5, 30, "int"),
    "n_tendencia": (20, 120, "int"),
    "cierre_frac": (0.5, 0.9, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_barrido, n_tendencia, cierre_frac, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    # Mínimo y máximo de las N barras previas, excluyendo la barra actual
    min_prev_n = low.shift(1).rolling(window=n_barrido, min_periods=n_barrido).min()
    max_prev_n = high.shift(1).rolling(window=n_barrido, min_periods=n_barrido).max()

    # Media móvil de tendencia estructural
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # Posición del cierre dentro del rango de la barra
    rango = (high - low).replace(0, np.nan)
    cierre_en_rango = (close - low) / rango

    penetra_minimo = low < min_prev_n
    recupera_minimo = close > min_prev_n
    cierre_fuerte = cierre_en_rango > cierre_frac
    tendencia_alcista = close > sma_tendencia

    out = pd.DataFrame(index=df.index)
    out["min_prev_n"] = min_prev_n
    out["max_prev_n"] = max_prev_n
    out["sma_tendencia"] = sma_tendencia
    out["cierre_en_rango"] = cierre_en_rango
    out["penetra_minimo"] = penetra_minimo
    out["recupera_minimo"] = recupera_minimo
    out["cierre_fuerte"] = cierre_fuerte
    out["tendencia_alcista"] = tendencia_alcista
    out["hold_bars_param"] = hold_bars

    return out


def generate_signals(df, n_barrido, n_tendencia, cierre_frac, hold_bars):
    ind = indicators(df, n_barrido, n_tendencia, cierre_frac, hold_bars)

    entries = (
        ind["penetra_minimo"]
        & ind["recupera_minimo"]
        & ind["cierre_fuerte"]
        & ind["tendencia_alcista"]
    ).fillna(False)

    low = df["low"]
    close = df["close"]
    n = len(df)

    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_idx_positions:
        stop_level = low.iloc[pos]
        target_level = ind["max_prev_n"].iloc[pos]
        limite = min(pos + hold_bars, n - 1)

        exit_pos = None
        # Recorre desde la barra siguiente a la entrada hasta el límite de tiempo
        for j in range(pos + 1, limite + 1):
            c = close.iloc[j]
            if not np.isnan(target_level) and c > target_level:
                exit_pos = j
                break
            if c < stop_level:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limite

        exits.iloc[exit_pos] = True

    return entries, exits