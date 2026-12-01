import numpy as np
import pandas as pd

PARAM_SPACE = {
    "dosis": (0.3, 3.5, "float"),
    "ventana_sigma": (20, 300, "int"),
    "objetivo": (0.15, 3.5, "float"),
    "tenencia": (1, 5, "int"),
}


def _bar_return_causal(close):
    """D_t = close_t / close_(t-4) - 1, desfase fijo en barras sobre el indice,
    sin ninguna agregacion por fecha. Puramente causal (solo usa el pasado)."""
    return close / close.shift(4) - 1.0


def _sigma_hora14(D_full, hours, ventana_sigma):
    """Desviacion tipica rodante de la propia serie D, calculada SOLO sobre
    las observaciones en barras de hora 14 (su mismo objeto), desplazada una
    observacion dentro de esa subsecuencia para no mirar la barra actual.
    Se devuelve reindexada al indice completo (NaN fuera de hora 14)."""
    mask14 = hours == 14
    idx14 = D_full.index[mask14]
    D_sub = D_full.loc[idx14]  # subserie en orden temporal, filtrada por hora (no por fecha)
    sigma_sub = D_sub.rolling(window=ventana_sigma, min_periods=ventana_sigma).std()
    sigma_sub = sigma_sub.shift(1)  # nunca incluye la observacion actual

    sigma_full = pd.Series(np.nan, index=D_full.index)
    sigma_full.loc[idx14] = sigma_sub.values
    return sigma_full


def indicators(df, dosis, ventana_sigma, objetivo, tenencia):
    close = df["close"]
    hours = df.index.hour

    D = _bar_return_causal(close)
    sigma_D = _sigma_hora14(D, hours, ventana_sigma)
    umbral_entrada = -dosis * sigma_D

    out = pd.DataFrame(index=df.index)
    out["D"] = D
    out["sigma_D"] = sigma_D
    out["umbral_entrada"] = umbral_entrada
    out["hora"] = hours
    return out


def generate_signals(df, dosis, ventana_sigma, objetivo, tenencia):
    close = df["close"].values
    hours = df.index.hour.values
    n = len(df)

    D_full = _bar_return_causal(df["close"])
    sigma_full = _sigma_hora14(D_full, df.index.hour, ventana_sigma)
    D_arr = D_full.values
    sigma_arr = sigma_full.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    entry_absD = 0.0
    block_count = 0

    for i in range(n):
        h = hours[i]

        if not in_pos:
            if h == 14:
                d = D_arr[i]
                s = sigma_arr[i]
                if (
                    not np.isnan(d)
                    and not np.isnan(s)
                    and s > 0.0
                    and d <= -dosis * s
                ):
                    entries[i] = True
                    in_pos = True
                    entry_price = close[i]
                    entry_absD = abs(d)
                    block_count = 0
            # si no hay posicion y h != 14, no hay nada que hacer
            continue

        # en posicion: nunca se evalua ni se ejecuta salida en el cierre de hora 22
        if h == 22:
            continue

        # las barras de hora 14 intermedias (otra sesion) no cuentan como bloque
        # y no permiten nueva entrada porque ya hay posicion viva
        if h not in (16, 18, 20):
            continue

        block_count += 1
        gain = close[i] / entry_price - 1.0
        objetivo_abs = objetivo * entry_absD

        if gain >= objetivo_abs or block_count >= tenencia:
            exits[i] = True
            in_pos = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits