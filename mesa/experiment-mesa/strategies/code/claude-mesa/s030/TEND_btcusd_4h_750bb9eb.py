import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (35, 95, "int"),
    "g": (0.15, 0.65, "float"),
    "H": (6, 22, "int"),
}

# Constantes fijas del enunciado (no son parametros libres)
_DESPLAZAMIENTO_ASCENSO = 9
_ATR_PERIODO = 14
_SMA_SALIDA_PERIODO = 20
_TOPE_DURO_TENENCIA = 24


def indicators(df, N, g, H):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    suelo = low.rolling(N).min()
    techo = high.rolling(N).max()
    medio = (suelo + techo) / 2.0

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(_ATR_PERIODO).mean()

    suelo_desplazado = suelo.shift(_DESPLAZAMIENTO_ASCENSO)
    ascenso = (suelo - suelo_desplazado) / atr14

    sma20 = close.rolling(_SMA_SALIDA_PERIODO).mean()

    out = pd.DataFrame(
        {
            "suelo": suelo,
            "techo": techo,
            "medio": medio,
            "atr14": atr14,
            "ascenso": ascenso,
            "sma20": sma20,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, g, H):
    ind = indicators(df, N, g, H)

    suelo = ind["suelo"].to_numpy()
    medio = ind["medio"].to_numpy()
    ascenso = ind["ascenso"].to_numpy()
    sma20 = ind["sma20"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hour0 = (df.index.hour == 0)

    H_eff = min(int(H), _TOPE_DURO_TENENCIA)

    in_pos = False
    bars_held = 0
    pending_exit = False

    for i in range(n):
        is_h0 = bool(hour0[i])

        if in_pos:
            bars_held += 1

            if pending_exit:
                if not is_h0:
                    exits[i] = True
                    in_pos = False
                    bars_held = 0
                    pending_exit = False
                # si sigue siendo barra de 00:00, la salida sigue pendiente
                continue

            if math.isnan(suelo[i]) or math.isnan(sma20[i]):
                continue

            cond_a = close[i] < suelo[i]
            cond_b = close[i] < sma20[i]
            cond_c = bars_held >= H_eff
            trigger = cond_a or cond_b or cond_c

            if trigger:
                if is_h0:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_pos = False
                    bars_held = 0
        else:
            if is_h0:
                continue
            if math.isnan(ascenso[i]) or math.isnan(medio[i]):
                continue

            cond1 = ascenso[i] >= g
            cond2 = close[i] > medio[i]

            if cond1 and cond2:
                entries[i] = True
                in_pos = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits