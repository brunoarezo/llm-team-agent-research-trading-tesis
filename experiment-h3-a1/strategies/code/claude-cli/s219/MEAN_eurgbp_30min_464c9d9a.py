import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_apertura": (2, 10, "int"),
    "n_vol": (20, 100, "int"),
    "k_disloc": (0.5, 3.0, "float"),
    "frac_vol": (1.0, 3.0, "float"),
    "stop_k": (1.0, 4.0, "float"),
}

# Constantes de calendario de mercado (no son parámetros libres: no cambian
# la naturaleza de la señal, solo fijan las horas de la sesión de Londres).
LONDON_OPEN_HOUR = 8    # hora local de apertura de Londres
EU_CLOSE_HOUR = 16      # hora local de cierre de la sesión europea
HOLD_MAX_BARS = 12      # techo de barras en posición (6h en barras de 30min)


def _causal_context(df, n_barras_apertura):
    """Construye, sin usar información futura, el contexto de sesión:
    referencia pre-Londres, número de barra dentro de la sesión y hora."""
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.date, index=idx)

    pre_london = hour < LONDON_OPEN_HOUR
    session_window = (hour >= LONDON_OPEN_HOUR) & (hour < EU_CLOSE_HOUR)

    # Cierre de referencia: último close antes de la apertura de Londres,
    # propagado hacia adelante SOLO dentro del mismo día (ffill causal).
    pre_close = df["close"].where(pre_london)
    ref_close = pre_close.groupby(date).ffill()

    # Número de barra (0-based) dentro de la sesión londinense, reinicia cada día.
    bar_in_session = session_window.astype(int).groupby(date).cumsum() - 1
    bar_in_session = bar_in_session.where(session_window, -1)

    in_open_window = session_window & (bar_in_session >= 0) & (bar_in_session < n_barras_apertura)

    return hour, ref_close, bar_in_session, in_open_window


def indicators(df, n_barras_apertura, n_vol, k_disloc, frac_vol, stop_k):
    hour, ref_close, bar_in_session, in_open_window = _causal_context(df, n_barras_apertura)

    cum_return = np.log(df["close"] / ref_close)

    bar_returns = np.log(df["close"] / df["close"].shift(1))
    # std causal: solo información hasta la barra anterior (shift(1) tras el rolling).
    rolling_std = bar_returns.rolling(n_vol, min_periods=n_vol).std().shift(1)

    bars_elapsed = (bar_in_session + 1).clip(lower=1)
    disloc_norm = cum_return / (rolling_std * np.sqrt(bars_elapsed))

    # Mediana móvil de volumen causal (excluye la barra actual) para el filtro de decil alto.
    vol_median = df["volume"].rolling(n_vol, min_periods=n_vol).median().shift(1)
    vol_ratio = df["volume"] / vol_median

    out = pd.DataFrame(index=df.index)
    out["ref_close"] = ref_close
    out["cum_return"] = cum_return
    out["bar_in_session"] = bar_in_session.astype(float)
    out["in_open_window"] = in_open_window.astype(float)
    out["rolling_std"] = rolling_std
    out["disloc_norm"] = disloc_norm
    out["vol_ratio"] = vol_ratio
    out["hour"] = hour.astype(float)
    return out


def generate_signals(df, n_barras_apertura, n_vol, k_disloc, frac_vol, stop_k):
    ind = indicators(df, n_barras_apertura, n_vol, k_disloc, frac_vol, stop_k)

    close = df["close"].to_numpy()
    hour = ind["hour"].to_numpy()
    in_open_window = ind["in_open_window"].to_numpy().astype(bool)
    disloc_norm = ind["disloc_norm"].to_numpy()
    vol_ratio = ind["vol_ratio"].to_numpy()
    ref_close = ind["ref_close"].to_numpy()
    rolling_std = ind["rolling_std"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_std = np.nan
    entry_ref = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            # 1) recuperación del precio de referencia pre-Londres
            if not np.isnan(entry_ref) and close[i] >= entry_ref:
                exit_now = True
            # 2) techo de barras en posición
            elif bars_held >= HOLD_MAX_BARS:
                exit_now = True
            # 3) cierre de la sesión europea
            elif hour[i] >= EU_CLOSE_HOUR:
                exit_now = True
            # 4) stop de pérdida: el desplazamiento resultó informativo, no mecánico
            elif (not np.isnan(entry_std)) and entry_std > 0.0 and \
                    close[i] <= entry_price - stop_k * entry_std:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_std = np.nan
                entry_ref = np.nan
                bars_held = 0
        else:
            valid_entry = (
                in_open_window[i]
                and not np.isnan(disloc_norm[i])
                and not np.isnan(vol_ratio[i])
                and not np.isnan(ref_close[i])
                and disloc_norm[i] <= -k_disloc
                and vol_ratio[i] < frac_vol
            )
            if valid_entry:
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                entry_std = rolling_std[i]
                entry_ref = ref_close[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits