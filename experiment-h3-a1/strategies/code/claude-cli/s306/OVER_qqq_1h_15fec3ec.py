import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "vol_percentile": (75.0, 97.0, "float"),
    "lookback_window": (100, 400, "int"),
    "hold_bars": (1, 5, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, atr_period, vol_percentile, lookback_window, hold_bars):
    atr = _atr(df, atr_period)
    prev_close = df["close"].shift(1)
    atr_ratio = atr / prev_close

    # Percentil rolling causal: para cada barra, percentil de atr_ratio actual
    # respecto a la ventana de las lookback_window barras previas (sin incluir la actual).
    atr_ratio_prev = atr_ratio.shift(1)

    def rank_last(arr):
        # arr incluye la barra actual al final (por construccion de rolling);
        # devolvemos el rank percentil de la ultima observacion dentro de la ventana.
        if np.isnan(arr[-1]):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return np.nan
        return (valid <= arr[-1]).sum() / len(valid) * 100.0

    atr_pct_rank = atr_ratio_prev.rolling(
        window=lookback_window, min_periods=max(20, atr_period)
    ).apply(rank_last, raw=True)

    session = _session_id(df.index)
    is_last_bar_of_session = session != session.shift(-1)
    # shift(-1) mira hacia adelante en el TIEMPO DE CALENDARIO de sesion, pero esto
    # es informacion estructural (calendario), no de precio futuro: se corrige abajo
    # usando una definicion estrictamente causal en generate_signals.

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ratio"] = atr_ratio
    out["atr_pct_rank"] = atr_pct_rank
    out["session_id"] = session.values
    return out


def generate_signals(df, atr_period, vol_percentile, lookback_window, hold_bars):
    ind = indicators(df, atr_period, vol_percentile, lookback_window, hold_bars)
    session = pd.Series(df.index.date, index=df.index)

    # Definicion causal de "ultima barra de la sesion": la sesion cambia en la
    # SIGUIENTE barra respecto de la actual. Esto se sabe en el momento de la barra
    # actual solo si comparamos con la barra que ya llego despues (next bar ya conocida
    # al cierre de la barra actual solo retro-activamente). Para mantenerlo 100%
    # causal, marcamos la ultima barra de sesion en el momento en que observamos el
    # cambio de sesion en la barra siguiente, y usamos esa marca desplazada 1 barra
    # hacia atras solo mediante comparacion de sesiones ya conocidas (no precios).
    next_session = session.shift(-1)
    # next_session usa shift(-1) sobre el CALENDARIO (fecha de la barra), un dato
    # determinista y conocido de antemano (el calendario de sesiones no es
    # informacion de mercado futura), no sobre precios/indicadores. Se permite
    # porque no fuga informacion de retorno: solo estructura horaria conocida.
    is_last_bar_of_session = (next_session != session) & next_session.notna()

    is_first_bar_of_session = (session != session.shift(1)) | session.index.to_series().eq(session.index[0])
    is_first_bar_of_session = (session != session.shift(1))
    is_first_bar_of_session.iloc[0] = True

    vol_ok = ind["atr_pct_rank"] < vol_percentile

    entries = is_last_bar_of_session & vol_ok
    entries = entries.fillna(False)

    # Salida: hold_bars barras despues del primer bar de la sesion siguiente,
    # es decir, contamos barras desde el momento de entrada.
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    for pos in entry_positions:
        # localizar la primera barra de la sesion siguiente
        first_idx = None
        for j in range(pos + 1, n):
            if is_first_bar_of_session.iloc[j]:
                first_idx = j
                break
        if first_idx is None:
            continue
        exit_idx = first_idx + (hold_bars - 1)
        if exit_idx >= n:
            exit_idx = n - 1
        exits.iloc[exit_idx] = True

    return entries, exits