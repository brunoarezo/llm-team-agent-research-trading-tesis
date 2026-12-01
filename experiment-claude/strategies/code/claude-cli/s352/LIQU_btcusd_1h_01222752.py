import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mediana": (50, 150, "int"),
    "k_rango": (1.5, 4.0, "float"),
    "pct_retorno": (0.80, 0.98, "float"),
    "recuperacion_min": (0.35, 0.65, "float"),
    "hold_max": (6, 24, "int"),
}


def indicators(df, n_mediana, k_rango, pct_retorno, recuperacion_min, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low)
    rango_rel = rango / close

    mediana_rango_rel = rango_rel.rolling(n_mediana, min_periods=n_mediana).median()

    retorno = close.pct_change()
    retorno_neg = (-retorno).clip(lower=0.0)
    umbral_retorno = retorno_neg.rolling(n_mediana, min_periods=n_mediana).quantile(pct_retorno)

    recuperacion = (close - low) / rango.replace(0.0, np.nan)

    es_bajista = (close < open_)

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["mediana_rango_rel"] = mediana_rango_rel
    out["retorno"] = retorno
    out["retorno_neg"] = retorno_neg
    out["umbral_retorno"] = umbral_retorno
    out["recuperacion"] = recuperacion
    out["es_bajista"] = es_bajista.astype(float)
    out["rango_extremo"] = (rango_rel > k_rango * mediana_rango_rel).astype(float)
    out["caida_fuerte"] = (retorno_neg > umbral_retorno).astype(float)
    out["recuperacion_ok"] = (recuperacion > recuperacion_min).astype(float)

    return out


def generate_signals(df, n_mediana, k_rango, pct_retorno, recuperacion_min, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low)
    rango_rel = rango / close
    mediana_rango_rel = rango_rel.rolling(n_mediana, min_periods=n_mediana).median()

    retorno = close.pct_change()
    retorno_neg = (-retorno).clip(lower=0.0)
    umbral_retorno = retorno_neg.rolling(n_mediana, min_periods=n_mediana).quantile(pct_retorno)

    recuperacion = (close - low) / rango.replace(0.0, np.nan)

    es_bajista = close < open_
    rango_extremo = rango_rel > (k_rango * mediana_rango_rel)
    caida_fuerte = retorno_neg > umbral_retorno
    recuperacion_ok = recuperacion > recuperacion_min

    condicion_entrada = (
        rango_extremo
        & es_bajista
        & caida_fuerte
        & recuperacion_ok
        & mediana_rango_rel.notna()
        & umbral_retorno.notna()
        & retorno.notna()
    )

    entries = condicion_entrada.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high_vals = high.values
    low_vals = low.values
    close_vals = close.values
    rango_vals = rango.values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        entry_high = high_vals[i]
        entry_low = low_vals[i]
        entry_rango = rango_vals[i]
        stop_level = entry_low - 0.5 * entry_rango

        limite = min(i + hold_max, n - 1)
        salida_idx = limite  # salida por tiempo por defecto

        for j in range(i + 1, limite + 1):
            if close_vals[j] > entry_high:
                salida_idx = j
                break
            if close_vals[j] < stop_level:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits