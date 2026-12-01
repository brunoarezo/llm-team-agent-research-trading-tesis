import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "n_impulso": (3, 20, "int"),
    "pctl_bajo": (0.05, 0.45, "float"),
    "hold_bars": (2, 30, "int"),
}


def indicators(df, n_rango, n_impulso, pctl_bajo, hold_bars):
    close = df["close"]

    min_close = close.rolling(n_rango, min_periods=n_rango).min()
    max_close = close.rolling(n_rango, min_periods=n_rango).max()
    rango = (max_close - min_close).replace(0, np.nan)
    rango_pct = (close - min_close) / rango

    ma_rango = close.rolling(n_rango, min_periods=n_rango).mean()

    retorno_impulso = close / close.shift(n_impulso) - 1.0

    out = pd.DataFrame(index=df.index)
    out["min_close"] = min_close
    out["max_close"] = max_close
    out["rango_pct"] = rango_pct
    out["ma_rango"] = ma_rango
    out["retorno_impulso"] = retorno_impulso
    return out


def generate_signals(df, n_rango, n_impulso, pctl_bajo, hold_bars):
    ind = indicators(df, n_rango, n_impulso, pctl_bajo, hold_bars)
    close = df["close"]

    # Franja horaria posterior al cierre de contado europeo (Xetra ~17:30 CET / 15:30 UTC)
    # y anterior al cierre de Nueva York (~22:00 CET / ~20:00-21:00 UTC). Se materializa
    # como una ventana horaria fija sobre el índice (asumido UTC), no como un corte puntual,
    # para que la entrada pueda producirse en cualquier barra ya cerrada dentro de la franja.
    minutos_del_dia = df.index.hour * 60 + df.index.minute
    inicio_franja = 15 * 60 + 30
    fin_franja = 21 * 60
    en_franja = pd.Series(
        (minutos_del_dia >= inicio_franja) & (minutos_del_dia < fin_franja),
        index=df.index,
    )

    condicion_rango_bajo = ind["rango_pct"] < pctl_bajo
    condicion_impulso_negativo = ind["retorno_impulso"] < 0.0

    entries = (en_franja & condicion_rango_bajo & condicion_impulso_negativo).fillna(False)

    # Salida 1: el cierre recupera la media móvil de n_rango barras.
    exit_ma = (close >= ind["ma_rango"]).fillna(False)

    # Salida 2: han transcurrido hold_bars barras desde la última entrada.
    # Cálculo causal: solo se propaga hacia adelante (ffill) el índice de entradas pasadas.
    posiciones = np.arange(len(df))
    idx_entrada = np.where(entries.to_numpy(), posiciones, np.nan)
    ultima_entrada = pd.Series(idx_entrada, index=df.index).ffill()
    barras_desde_entrada = posiciones - ultima_entrada.to_numpy()
    exit_time = pd.Series(
        np.where(
            np.isnan(ultima_entrada.to_numpy()),
            False,
            barras_desde_entrada >= hold_bars,
        ),
        index=df.index,
    )

    exits = (exit_ma | exit_time).fillna(False)

    return entries, exits