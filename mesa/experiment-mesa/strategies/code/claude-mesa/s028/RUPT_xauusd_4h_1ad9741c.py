import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 30, "int"),
    "suelo_min": (0.30, 0.65, "float"),
    "colchon_min": (0.05, 0.40, "float"),
    "tenencia": (8, 24, "int"),
}


def indicators(df, ventana, suelo_min, colchon_min, tenencia):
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
    atr20 = tr.rolling(20, min_periods=20).mean().shift(1)

    techo_ventana = high.shift(1).rolling(ventana, min_periods=ventana).max()
    suelo_ventana = low.shift(1).rolling(ventana, min_periods=ventana).min()
    suelo_reciente = low.shift(1).rolling(6, min_periods=6).min()

    rango_ventana = (techo_ventana - suelo_ventana).replace(0, np.nan)
    absorcion = (suelo_reciente - suelo_ventana) / rango_ventana

    nivel_ruptura = techo_ventana + colchon_min * atr20

    suelo_movil_actual = low.shift(1).rolling(6, min_periods=6).min()

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["techo_ventana"] = techo_ventana
    out["suelo_ventana"] = suelo_ventana
    out["suelo_reciente"] = suelo_reciente
    out["absorcion"] = absorcion
    out["nivel_ruptura"] = nivel_ruptura
    out["suelo_movil_actual"] = suelo_movil_actual
    return out


def generate_signals(df, ventana, suelo_min, colchon_min, tenencia):
    ind = indicators(df, ventana, suelo_min, colchon_min, tenencia)

    hora = df.index.hour if hasattr(df.index, "hour") else pd.Series(
        [None] * len(df), index=df.index
    )
    no_medianoche = pd.Series(hora, index=df.index) != 0

    ruptura = df["close"] > ind["nivel_ruptura"]
    suelo_absorbido = ind["absorcion"] >= suelo_min

    entradas = (
        ruptura
        & suelo_absorbido
        & no_medianoche
        & ind["atr20"].notna()
        & ind["techo_ventana"].notna()
        & ind["suelo_ventana"].notna()
        & ind["suelo_reciente"].notna()
    )
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    idx_medianoche = no_medianoche.values == False  # noqa: E712
    suelo_movil_vals = ind["suelo_movil_actual"].values
    close_vals = df["close"].values
    entradas_vals = entradas.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            suelo_val = suelo_movil_vals[i]
            rompe_suelo = (not np.isnan(suelo_val)) and (close_vals[i] < suelo_val)
            cumplio_tenencia = barras_en_posicion >= tenencia

            if rompe_suelo or cumplio_tenencia:
                if idx_medianoche[i] and i + 1 < n:
                    # posponer la salida a la siguiente barra
                    pass
                else:
                    salidas.iloc[i] = True
                    en_posicion = False
                    barras_en_posicion = 0
                    continue

            if (rompe_suelo or cumplio_tenencia) and idx_medianoche[i]:
                # buscar la siguiente barra disponible para liquidar
                j = i + 1
                if j < n:
                    salidas.iloc[j] = True
                    en_posicion = False
                    barras_en_posicion = 0

        if (not en_posicion) and entradas_vals[i]:
            en_posicion = True
            barras_en_posicion = 0

    return entradas, salidas