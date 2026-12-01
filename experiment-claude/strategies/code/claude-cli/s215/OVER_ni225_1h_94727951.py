import numpy as np
import pandas as pd

PARAM_SPACE = {
    "rango_n": (5, 30, "int"),          # ventana (en nº de cierres de sesión) para la mediana del rango verdadero
    "umbral_tr": (0.5, 1.5, "float"),   # multiplicador sobre esa mediana: cierre "ordenado" si TR < mediana*umbral_tr
    "posicion_cierre": (0.05, 0.5, "float"),  # cierre debe quedar por encima del mínimo de sesión en esta fracción del rango
    "hold_bars": (1, 10, "int"),        # nº de barra (contando desde la apertura=1) de la sesión siguiente en que se sale
}


def _session_boundaries(df):
    """Identifica, de forma causal, la barra de apertura y la de cierre de cada
    sesión japonesa a partir de la hora propia de cada timestamp (dato conocido
    de antemano por el calendario del mercado, no información futura de precio)."""
    hours = df.index.hour
    opening_hour = hours.min()
    closing_hour = hours.max()
    is_open = pd.Series(hours == opening_hour, index=df.index)
    is_close = pd.Series(hours == closing_hour, index=df.index)
    return is_open, is_close


def indicators(df, rango_n, umbral_tr, posicion_cierre, hold_bars):
    day_id = df.index.normalize()
    is_open, is_close = _session_boundaries(df)

    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # rango de sesión acumulado de forma causal (solo mira hacia atrás dentro del día)
    session_high = df.groupby(day_id)["high"].cummax()
    session_low = df.groupby(day_id)["low"].cummin()
    session_range = session_high - session_low
    close_pos_frac = (df["close"] - session_low) / session_range.replace(0, np.nan)

    # mediana del rango verdadero calculada solo sobre barras de cierre de sesión,
    # usando exclusivamente cierres pasados y el actual (sin mirar al futuro)
    tr_at_close = true_range[is_close]
    median_tr_close_only = tr_at_close.rolling(window=rango_n, min_periods=rango_n).median()
    median_tr = pd.Series(np.nan, index=df.index)
    median_tr.loc[median_tr_close_only.index] = median_tr_close_only.values

    bars_since_open = df.groupby(day_id).cumcount()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["session_range"] = session_range
    out["close_pos_frac"] = close_pos_frac
    out["median_tr_close"] = median_tr
    out["bars_since_open"] = bars_since_open
    out["is_session_open"] = is_open.astype(int)
    out["is_session_close"] = is_close.astype(int)
    out["hold_bars_target"] = hold_bars - 1
    return out


def generate_signals(df, rango_n, umbral_tr, posicion_cierre, hold_bars):
    ind = indicators(df, rango_n, umbral_tr, posicion_cierre, hold_bars)

    is_close = ind["is_session_close"].astype(bool)
    is_open = ind["is_session_open"].astype(bool)

    cierre_ordenado = ind["true_range"] < (ind["median_tr_close"] * umbral_tr)
    cierre_en_maximos = ind["close_pos_frac"] >= posicion_cierre

    entries = (is_close & cierre_ordenado.fillna(False) & cierre_en_maximos.fillna(False)).fillna(False)

    n = len(df)
    open_positions = np.flatnonzero(is_open.values)
    entry_positions = np.flatnonzero(entries.values)

    exit_positions = []
    for i in entry_positions:
        k = np.searchsorted(open_positions, i, side="right")
        if k < len(open_positions):
            exit_pos = open_positions[k] + (hold_bars - 1)
            if exit_pos < n:
                exit_positions.append(exit_pos)

    exits = pd.Series(False, index=df.index)
    if exit_positions:
        exits.iloc[np.unique(exit_positions)] = True

    return entries, exits