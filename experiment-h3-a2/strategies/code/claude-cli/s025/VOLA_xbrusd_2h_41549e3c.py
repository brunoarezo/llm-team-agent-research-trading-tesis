import pandas as pd
import numpy as np

PARAM_SPACE = {
    "p": (5, 30, "int"),          # ventana para la media de TR (referencia de varianza normal)
    "m": (1.2, 3.5, "float"),     # múltiplo de TR medio que define una barra de rango extremo
    "q": (0.1, 0.5, "float"),     # fracción del rango que define el "cuartil inferior" del cierre
    "s": (0.2, 3.0, "float"),     # múltiplo de ATR para el stop lógico bajo el mínimo de entrada
    "k": (2, 10, "int"),          # ventana corta de TR para detectar la contracción de varianza
}


def indicators(df, p, m, q, s, k):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media de TR de las p barras estrictamente previas a la barra actual (sin la barra actual).
    avg_tr_p_prior = tr.rolling(p).mean().shift(1)
    # ATR "vivo": media de TR de las últimas p barras cerradas, incluida la actual.
    avg_tr_p = tr.rolling(p).mean()
    # Media corta de TR (k barras) usada para detectar la normalización de la varianza.
    avg_tr_short = tr.rolling(k).mean()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng  # posición relativa del cierre dentro de su propio rango

    raw_entry_cond = (
        (tr > m * avg_tr_p_prior)
        & (close < open_)
        & (close_pos < q)
    )

    # La barra de entrada real es la siguiente a la señal (se compra en su apertura).
    entry_bar_marker = raw_entry_cond.shift(1).fillna(False)
    entry_bar_high = high.where(entry_bar_marker).ffill()
    entry_bar_low = low.where(entry_bar_marker).ffill()

    # Se desplaza una barra más: la barra de entrada no puede usarse como referencia contra
    # sí misma (evita un cierre trivial en la misma barra en que se abre la posición).
    entry_ref_high = entry_bar_high.shift(1)
    entry_ref_low = entry_bar_low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["avg_tr_p_prior"] = avg_tr_p_prior
    out["avg_tr_p"] = avg_tr_p
    out["avg_tr_short"] = avg_tr_short
    out["close_pos"] = close_pos
    out["entry_ref_high"] = entry_ref_high
    out["entry_ref_low"] = entry_ref_low
    out["raw_entry_cond"] = raw_entry_cond.astype(float)

    return out


def generate_signals(df, p, m, q, s, k):
    ind = indicators(df, p, m, q, s, k)

    entries = ind["raw_entry_cond"].fillna(0).astype(bool)

    normalization_exit = ind["avg_tr_short"] < ind["avg_tr_p"]
    recover_exit = df["high"] >= ind["entry_ref_high"]
    stop_exit = df["close"] < (ind["entry_ref_low"] - s * ind["avg_tr_p"])

    exits = (normalization_exit | recover_exit | stop_exit).fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False)
    exits = exits.reindex(df.index).fillna(False)

    return entries, exits