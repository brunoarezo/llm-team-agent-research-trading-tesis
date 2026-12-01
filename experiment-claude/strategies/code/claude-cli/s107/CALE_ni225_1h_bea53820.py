import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_gap": (0.3, 3.0, "float"),
    "hold_bars": (2, 8, "int"),
    "ventana_nocturna": (3, 10, "int"),
    "retorno_min": (0.0, 0.5, "float"),
}


def _is_tuesday(df):
    return df.index.dayofweek == 1


def indicators(df, umbral_gap, hold_bars, ventana_nocturna, retorno_min):
    close = df["close"]

    # Retorno "nocturno": variación del propio ni225 durante la ventana de
    # barras ya cerradas previas a la actual (proxy de la sesión americana
    # del lunes ya conocida, sin usar datos futuros).
    ref_close = close.shift(ventana_nocturna)
    retorno_nocturno = (close.shift(1) - ref_close) / ref_close * 100.0

    out = pd.DataFrame(index=df.index)
    out["retorno_nocturno_pct"] = retorno_nocturno
    out["es_martes"] = _is_tuesday(df)
    out["umbral_gap"] = umbral_gap
    out["retorno_min"] = retorno_min
    return out


def generate_signals(df, umbral_gap, hold_bars, ventana_nocturna, retorno_min):
    ind = indicators(df, umbral_gap, hold_bars, ventana_nocturna, retorno_min)

    retorno_nocturno = ind["retorno_nocturno_pct"]
    es_martes = ind["es_martes"]

    condicion_entrada = (
        es_martes
        & (retorno_nocturno > retorno_min)
        & (retorno_nocturno < umbral_gap)
    )

    entries = condicion_entrada.fillna(False)

    # Salida fija: hold_bars barras después de la entrada, dentro de la
    # misma sesión (no se impone límite de sesión explícito porque el
    # dataframe ya viene segmentado por barras horarias intradía).
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits