import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (1.5, 5.0, "float"),   # horas desde la apertura del contado
    "k_ret": (0.2, 3.0, "float"),         # múltiplo del ATR exigido al retorno acumulado
    "n_atr": (5, 30, "int"),              # nº de barras para el ATR
    "hold_bars": (1, 10, "int"),          # barras que se mantiene la posición
}

_BAR_HOURS = 0.5            # timeframe = 30 min
_SESSION_HOURS = 6.5        # sesión de contado NDX: 9:30-16:00
_SESSION_BARS = int(round(_SESSION_HOURS / _BAR_HOURS))  # 13 barras/sesión, constante fija (no derivada de los datos)


def _session_key(df):
    # clave de sesión (día calendario) usada solo para agrupar; no aporta info futura
    return pd.Series(df.index.date, index=df.index)


def indicators(df, hora_inicio, k_ret, n_atr, hold_bars):
    session = _session_key(df)
    grp = df.groupby(session)

    # posición causal de la barra dentro de la sesión: 0,1,2,... según van llegando.
    # (cumcount solo mira barras pasadas y la actual, nunca el tamaño total de la sesión)
    bars_since_open = grp.cumcount().astype(float)

    # precio de apertura de la sesión: se conoce desde la primera barra del día en adelante
    session_open = grp['open'].transform('first')

    # retorno acumulado (en precio) desde la apertura hasta el cierre de la barra actual
    ret_from_open = df['close'] - session_open

    # ATR causal: usa solo la barra actual y barras pasadas
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    threshold = k_ret * atr

    # barra objetivo de la ventana de rebalanceo, fija por sesión (no depende de datos futuros)
    entry_bar_offset = min(int(round(hora_inicio / _BAR_HOURS)), _SESSION_BARS - 1)

    out = pd.DataFrame(index=df.index)
    out['bars_since_open'] = bars_since_open
    out['session_open'] = session_open
    out['ret_from_open'] = ret_from_open
    out['atr'] = atr
    out['threshold'] = threshold
    out['ret_minus_threshold'] = ret_from_open - threshold
    out['entry_bar_offset'] = float(entry_bar_offset)
    out['session_bars'] = float(_SESSION_BARS)
    return out


def generate_signals(df, hora_inicio, k_ret, n_atr, hold_bars):
    ind = indicators(df, hora_inicio, k_ret, n_atr, hold_bars)

    bars_since_open = ind['bars_since_open']
    entry_bar_offset = min(int(round(hora_inicio / _BAR_HOURS)), _SESSION_BARS - 1)

    is_entry_bar = bars_since_open == float(entry_bar_offset)
    valid_atr = ind['atr'].notna()
    momentum_up = ind['ret_from_open'] > ind['threshold']

    entries = (is_entry_bar & valid_atr & momentum_up).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    bars_since_open_arr = bars_since_open.to_numpy()
    entries_arr = entries.to_numpy()

    # Para cada entrada, el momento de salida se fija con datos conocidos en la propia
    # barra de entrada (hold_bars y su posición dentro de la sesión): no se consulta
    # ningún dato futuro, solo se cuenta cuántas barras quedan según el calendario fijo
    # de la sesión (constante _SESSION_BARS), no según el tamaño real observado.
    entry_positions = np.where(entries_arr)[0]
    for i in entry_positions:
        remaining_in_session = (_SESSION_BARS - 1) - int(bars_since_open_arr[i])
        remaining_in_session = max(remaining_in_session, 0)
        exit_offset = min(int(hold_bars), remaining_in_session)
        exit_i = i + exit_offset
        if exit_i >= n:
            exit_i = n - 1
        exits.iloc[exit_i] = True

    return entries, exits