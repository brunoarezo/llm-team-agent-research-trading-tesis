import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Bitcoin 2h: quiebre del techo que cierra clavado en el techo de su propia
# barra, con el cociente P definido explicitamente para la barra plana.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "q": (0.3, 0.9, "float"),       # fraccion del rango propio donde debe cerrar la barra de decision
    "n_hi": (15, 130, "int"),       # ventana (barras) para el techo C, congelada hasta t-1
    "hold": (8, 50, "int"),         # tiempo maximo en barras dentro de la operacion
}

# Constantes del mecanismo, independientes de la rejilla de busqueda.
INVALID_WINDOW = 24   # ventana FIJA (2 dias) para el nivel de invalidacion S
MAX_HOLD_CAP = 42      # techo absoluto de tenencia (3.5 dias), no atado a n_hi
EXCLUDED_HOURS = (0, 22)  # barras de las 00:00 y 22:00 no pueden ser barra de decision


def indicators(df, q, n_hi, hold):
    """Valores continuos intermedios: P (posicion del cierre en su rango),
    C (techo movil congelado) y S (nivel de invalidacion congelado por barra)."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    # P = donde cierra la barra dentro de su propio rango; barra plana -> P = 1
    with np.errstate(divide="ignore", invalid="ignore"):
        p_raw = (close - low) / rng
    P = p_raw.where(rng > 0, 1.0)
    P = P.fillna(1.0)

    # C = maximo de los maximos de t-n_hi .. t-1, nunca incluye la barra t
    C = high.shift(1).rolling(window=n_hi, min_periods=n_hi).max()

    # S = minimo de los minimos de t-23 .. t (ventana fija de 24 barras), conocido al cierre de t
    S = low.rolling(window=INVALID_WINDOW, min_periods=INVALID_WINDOW).min()

    out = pd.DataFrame(
        {
            "P": P,
            "C": C,
            "S": S,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, q, n_hi, hold):
    ind = indicators(df, q, n_hi, hold)

    close = df["close"].to_numpy()
    C = ind["C"].to_numpy()
    P = ind["P"].to_numpy()
    S_arr = ind["S"].to_numpy()

    try:
        hours = df.index.hour.to_numpy()
    except AttributeError:
        hours = np.full(len(df), -1)

    is_decision_eligible = ~np.isin(hours, EXCLUDED_HOURS)

    n = len(df)
    valid = ~np.isnan(C) & ~np.isnan(S_arr) & ~np.isnan(P) & ~np.isnan(close)

    raw_signal = (
        valid
        & is_decision_eligible
        & (close > C)
        & (P >= q)
    )

    effective_hold = int(min(hold, MAX_HOLD_CAP))

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    s_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_invalid = close[i] < s_level
            hit_hold = bars_held >= effective_hold
            if hit_invalid or hit_hold:
                exits[i] = True
                in_position = False
                s_level = np.nan
                bars_held = 0
            continue

        if raw_signal[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            s_level = S_arr[i]  # congelado en la propia barra de decision t

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits