import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (60, 200, "int"),   # ventana de la desv. típica de retornos 4h, cerrada (sin la barra en curso)
    "k": (0.5, 3.0, "float"),         # múltiplo de la desv. típica que define un viernes "comprado con fuerza"
    "m": (0.5, 3.0, "float"),         # múltiplo de la desv. típica que define el objetivo de reversión
    "n_bars": (3, 8, "int"),          # barras de 4h máximas en posición tras la entrada (lunes-martes)
}

_BARS_PER_DAY = 6  # 24h / 4h: una sesión diaria completa en barras de 4h


def indicators(df, vol_window, k, m, n_bars):
    close = df["close"]

    # Retorno de la sesión previa (proxy de "desde el cierre del jueves" cuando
    # la barra evaluada es la última del viernes): comparación contra el cierre
    # de 6 barras (1 día) atrás. Solo usa datos ya cerrados.
    session_return = close.pct_change(_BARS_PER_DAY)

    # Desviación típica de los retornos de 4h en una ventana cerrada de
    # vol_window barras, excluyendo la barra en curso (shift(1) adicional).
    bar_returns = close.pct_change()
    vol = bar_returns.rolling(vol_window).std().shift(1)

    zscore = session_return / vol

    # Hueco temporal entre barras consecutivas: identifica la primera barra
    # disponible tras el cierre de fin de semana (backward-looking, seguro).
    time_diff_hours = df.index.to_series().diff().dt.total_seconds() / 3600.0
    is_week_start = (time_diff_hours > 24).fillna(False)

    # Condición de "franco comprado con fuerza" evaluada en cada barra
    # (se usará, desplazada un paso hacia delante, en la barra siguiente).
    plunge_condition = session_return < (-k * vol)

    entry_signal = is_week_start & plunge_condition.shift(1).fillna(False)

    target_return = m * vol

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["vol"] = vol
    out["zscore"] = zscore
    out["is_week_start"] = is_week_start.astype(float)
    out["plunge_condition"] = plunge_condition.astype(float)
    out["entry_signal"] = entry_signal.astype(float)
    out["target_return"] = target_return
    return out


def generate_signals(df, vol_window, k, m, n_bars):
    ind = indicators(df, vol_window, k, m, n_bars)

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_signal = ind["entry_signal"].astype(bool).to_numpy()
    vol_arr = ind["vol"].to_numpy()
    close_arr = close.to_numpy()

    entry_positions = np.where(entry_signal)[0]

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            # ya hay una posición abierta: no se apilan entradas
            continue
        if pos >= n - 1:
            # no queda ninguna barra futura donde poder salir
            continue

        entries.iloc[pos] = True
        entry_price = close_arr[pos]
        vol_ref = vol_arr[pos]
        target = m * vol_ref if np.isfinite(vol_ref) else np.inf

        max_hold_pos = min(pos + n_bars, n - 1)
        exit_pos = max_hold_pos
        for j in range(pos + 1, max_hold_pos + 1):
            cum_ret = close_arr[j] / entry_price - 1.0
            if cum_ret > target:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits