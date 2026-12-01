import pandas as pd
import numpy as np
import math

# Constantes estructurales (no se optimizan): duración típica de la sesión de
# Tokio en barras de 1h y periodo estándar del ATR. No forman parte de la
# tesis de reversión que se está probando, son parámetros de gestión/reloj.
SESSION_LEN_BARS = 6   # ~6 horas de sesión de Tokio tras la apertura
ATR_PERIOD = 14         # periodo estándar para el ATR

PARAM_SPACE = {
    "hora_apertura": (0, 23, "int"),   # hora (según el índice del df) de la primera barra de la sesión de Tokio
    "ventana_noche": (2, 12, "int"),   # nº de barras hacia atrás que definen la ventana nocturna
    "k_caida": (0.3, 3.0, "float"),    # umbral de caída nocturna, en múltiplos de ATR
    "n_tend": (10, 60, "int"),         # ventana de la SMA de tendencia (filtro de mercado alcista estructural)
    "hold_bars": (1, 10, "int"),       # nº máximo de barras en la operación tras la entrada
}


def indicators(df, hora_apertura, ventana_noche, k_caida, n_tend, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno bruto de la ventana nocturna: close actual vs close de
    # 'ventana_noche' barras atrás (información ya cerrada, sin lookahead).
    close_prenoche = close.shift(ventana_noche)
    ret_noche = close - close_prenoche

    # ATR causal (trailing), usado para normalizar la caída nocturna.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_PERIOD).mean()

    ret_noche_atr = ret_noche / atr

    # Filtro de tendencia estructural.
    sma_tend = close.rolling(n_tend).mean()

    # Marca continua (0/1) de si la barra es la de apertura de Tokio.
    es_hora_apertura = (df.index.hour == hora_apertura).astype(int)

    out = pd.DataFrame(
        {
            "close_prenoche": close_prenoche,
            "ret_noche": ret_noche,
            "atr": atr,
            "ret_noche_atr": ret_noche_atr,
            "sma_tend": sma_tend,
            "es_hora_apertura": es_hora_apertura,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_apertura, ventana_noche, k_caida, n_tend, hold_bars):
    ind = indicators(df, hora_apertura, ventana_noche, k_caida, n_tend, hold_bars)

    n = len(df)
    close = df["close"].to_numpy()
    ret_noche_atr = ind["ret_noche_atr"].to_numpy()
    sma_tend = ind["sma_tend"].to_numpy()
    close_prenoche = ind["close_prenoche"].to_numpy()
    es_apertura = ind["es_hora_apertura"].to_numpy().astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    target_level = np.nan
    deadline_i = -1
    session_end_i = -1

    for i in range(n):
        if in_position:
            hit_target = close[i] >= target_level
            hit_deadline = i >= deadline_i
            hit_session_end = i >= session_end_i
            if hit_target or hit_deadline or hit_session_end:
                exits[i] = True
                in_position = False
            continue

        # Solo se evalúa la entrada en la barra de apertura de Tokio.
        if not es_apertura[i]:
            continue

        cp = close_prenoche[i]
        rn = ret_noche_atr[i]
        st = sma_tend[i]
        if np.isnan(cp) or np.isnan(rn) or np.isnan(st):
            continue

        caida_anormal = rn < -k_caida          # (a) caída nocturna anormalmente profunda
        en_tendencia_alcista = close[i] > st    # (b) no comprar en mercado bajista estructural

        if caida_anormal and en_tendencia_alcista:
            entries[i] = True
            in_position = True
            target_level = cp
            deadline_i = i + hold_bars
            session_end_i = i + SESSION_LEN_BARS

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s