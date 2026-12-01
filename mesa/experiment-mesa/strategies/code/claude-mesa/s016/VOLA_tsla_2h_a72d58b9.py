import pandas as pd
import numpy as np

# Numero minimo de barras intradia que, por construccion horaria del
# instrumento (sesion regular ~6.5h con barras de 2h => minimo 4 barras),
# se garantiza que existiran SIEMPRE en una fecha dada. Es un dato de
# calendario del mercado (no se calcula a partir de barras futuras del
# dataset): sirve de ancla causal para saber, sin mirar adelante, cuantas
# barras como maximo quedan por delante dentro de la misma fecha.
MIN_BARS_PER_DATE = 4
LAST_BAR_POS = MIN_BARS_PER_DATE - 1  # posicion (0-indexada) de la ultima barra garantizada de la fecha

PARAM_SPACE = {
    "kmax": (0.6, 2.2, "float"),
    "qtop": (0.40, 0.90, "float"),
    "n_atr": (8, 60, "int"),
    "hold": (1, 4, "int"),
}


def _pos_in_date(df):
    """Posicion (0,1,2,...) de cada barra dentro de su propia fecha.
    Usa solo cumcount hacia adelante: para la barra i depende unicamente
    de las barras 0..i, nunca de barras posteriores."""
    date_key = pd.Series(df.index.date, index=df.index)
    return date_key.groupby(date_key).cumcount()


def indicators(df, kmax, qtop, n_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    valid_range = high > low

    tr = high - low
    # ATR_i = media de TR de las n_atr barras ANTERIORES a i (dato cerrado,
    # no incluye la barra i): shift(1) hacia atras + rolling hacia atras.
    atr = tr.shift(1).rolling(n_atr, min_periods=n_atr).mean()

    bar_pos = pd.Series(np.nan, index=df.index)
    bar_pos[valid_range] = (close[valid_range] - low[valid_range]) / (
        high[valid_range] - low[valid_range]
    )

    pos_in_date = _pos_in_date(df)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "bar_pos": bar_pos,
            "pos_in_date": pos_in_date.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, kmax, qtop, n_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    idx = df.index
    n = len(df)

    valid_range = high > low

    tr = high - low
    atr = tr.shift(1).rolling(n_atr, min_periods=n_atr).mean()

    bar_pos = pd.Series(np.nan, index=idx)
    bar_pos[valid_range] = (close[valid_range] - low[valid_range]) / (
        high[valid_range] - low[valid_range]
    )

    pos_in_date = _pos_in_date(df)

    # Candidata de expansion de rango con cierre en la cola alta, evaluada
    # SOLO con informacion cerrada de la propia barra i y barras anteriores.
    raw_signal = (tr >= kmax * atr) & (bar_pos >= qtop) & valid_range
    raw_signal = raw_signal.fillna(False)

    # La barra i se descarta como senal si no se puede garantizar, usando
    # solo el dato de calendario conocido de antemano (MIN_BARS_PER_DATE),
    # que la barra i+1 siga perteneciendo a la misma fecha. No se usa
    # ningun shift(-1) ni conteo de barras futuras reales: es una cota fija.
    can_continue_same_date = pos_in_date < LAST_BAR_POS
    raw_signal = raw_signal & can_continue_same_date

    # No operar barras de las 00:00 del broker (entrada ni salida).
    not_midnight = pd.Series(idx.hour != 0, index=idx)

    dates = pd.Series(idx.date, index=idx)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    sig = raw_signal.to_numpy()
    pos_arr = pos_in_date.to_numpy()
    midnight_ok = not_midnight.to_numpy()
    dates_arr = dates.to_numpy()

    in_position = False
    exit_target = -1
    entry_date = None

    for i in range(n):
        if in_position:
            # Red de seguridad causal: si la fecha cambio antes de llegar
            # al objetivo (caso raro de jornada corta), se fuerza la salida
            # ya mismo usando solo el dato de la barra actual (no futuro).
            date_changed = dates_arr[i] != entry_date
            if i >= exit_target or date_changed:
                exits.iloc[i] = True
                in_position = False
                exit_target = -1
                entry_date = None
            continue

        # Posible entrada: la senal vive en la barra anterior (i-1) y se
        # ejecuta al open de la barra i, solo si i sigue en la misma fecha.
        if i > 0 and sig[i - 1] and midnight_ok[i] and dates_arr[i] == dates_arr[i - 1]:
            entries.iloc[i] = True
            in_position = True
            entry_date = dates_arr[i]
            remaining_to_last = LAST_BAR_POS - pos_arr[i]
            if remaining_to_last < 0:
                remaining_to_last = 0
            exit_target = i + min(hold, int(remaining_to_last))
            if exit_target >= n:
                exit_target = n - 1

    return entries, exits