import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (5, 30, "int"),
    "r": (1.0, 2.5, "float"),
    "hold": (4, 25, "int"),
}


def indicators(df, k, r, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero de la barra actual (contemporáneo)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Nivel: máximo de los highs de las k barras cerradas anteriores (excluye la actual)
    nivel = high.shift(1).rolling(window=k, min_periods=k).max()

    # ATR de esas mismas k barras anteriores (excluye el tr de la barra actual)
    atr = tr.shift(1).rolling(window=k, min_periods=k).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["nivel"] = nivel
    out["atr"] = atr
    out["expansion"] = tr / atr
    return out


def generate_signals(df, k, r, hold):
    ind = indicators(df, k, r, hold)
    close = df["close"]

    hora = df.index.hour

    ruptura = close > ind["nivel"]
    expansion_ok = ind["tr"] >= (r * ind["atr"])
    hora_ok = hora != 0
    valido = ind["nivel"].notna() & ind["atr"].notna()

    entries = ruptura & expansion_ok & hora_ok & valido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    nivel_entrada = np.nan

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                nivel_entrada = ind["nivel"].iloc[i]
                # evitar reentradas simultáneas: no se vuelve a evaluar entrada hasta cerrar
        else:
            barras_transcurridas = i - entry_idx
            cierre_por_tiempo = barras_transcurridas >= hold
            cierre_por_nivel = close.iloc[i] < nivel_entrada

            if cierre_por_tiempo or cierre_por_nivel:
                salida_i = i
                # desplazar si la hora de broker de la barra de salida es 00
                if df.index[salida_i].hour == 0 and salida_i + 1 < n:
                    salida_i = salida_i + 1
                exits.iloc[salida_i] = True
                in_position = False
                entry_idx = -1
                nivel_entrada = np.nan
            else:
                # mientras está en posición, no se generan nuevas entradas
                entries.iloc[i] = False

    # Asegurar que no haya entradas mientras ya hay posición abierta (por el loop ya se respeta,
    # pero se refuerza por claridad ante el bloqueo "sin posición abierta")
    return entries, exits