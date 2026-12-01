import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (8, 30, "int"),
    "suelo_ventana": (3, 10, "int"),
    "suelo_min": (0.35, 0.90, "float"),
    "tenencia": (4, 20, "int"),
}


def indicators(df, ventana, suelo_ventana, suelo_min, tenencia):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    # Caja de referencia: ventana barras anteriores, excluyendo la barra de decisión actual.
    max_caja = prev_high.rolling(ventana).max()
    min_caja = prev_low.rolling(ventana).min()
    rango_caja = max_caja - min_caja

    # Suelo reciente (ultimas suelo_ventana barras cerradas anteriores a la decision)
    min_suelo = prev_low.rolling(suelo_ventana).min()

    absorcion_suelo = (min_suelo - min_caja) / rango_caja.replace(0, np.nan)

    nivel_ruptura = max_caja + 0.15 * atr20

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["max_caja"] = max_caja
    out["min_caja"] = min_caja
    out["rango_caja"] = rango_caja
    out["min_suelo"] = min_suelo
    out["absorcion_suelo"] = absorcion_suelo
    out["nivel_ruptura"] = nivel_ruptura
    out["close"] = close
    return out


def generate_signals(df, ventana, suelo_ventana, suelo_min, tenencia):
    ind = indicators(df, ventana, suelo_ventana, suelo_min, tenencia)

    close = df["close"]
    hora = df.index.hour

    ruptura = close > ind["nivel_ruptura"]
    suelo_ok = ind["absorcion_suelo"] >= suelo_min
    no_medianoche = hora != 0

    datos_validos = (
        ind["max_caja"].notna()
        & ind["min_caja"].notna()
        & ind["min_suelo"].notna()
        & ind["atr20"].notna()
        & (ind["rango_caja"] > 0)
    )

    entries = ruptura & suelo_ok & no_medianoche & datos_validos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    min_suelo_al_entrar = ind["min_suelo"]

    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        suelo_ref = min_suelo_al_entrar.iloc[pos]
        if pd.isna(suelo_ref):
            continue

        exit_pos = None
        # Salida anticipada: cierre cae por debajo del minimo del suelo de referencia,
        # evaluado en barras posteriores a la entrada.
        for j in range(pos + 1, n):
            if close.iloc[j] < suelo_ref:
                exit_pos = j
                break
            if j - pos >= tenencia:
                exit_pos = j
                break

        if exit_pos is None:
            continue

        # Si la salida por tenencia (no por ruptura de suelo) cae en barra de 00:00,
        # se liquida en la siguiente barra disponible.
        tocó_tenencia = (exit_pos - pos) >= tenencia and not (
            close.iloc[exit_pos] < suelo_ref and (exit_pos - pos) < tenencia
        )
        if tocó_tenencia and df.index[exit_pos].hour == 0 and exit_pos + 1 < n:
            exit_pos = exit_pos + 1

        exits.iloc[exit_pos] = True

    return entries, exits