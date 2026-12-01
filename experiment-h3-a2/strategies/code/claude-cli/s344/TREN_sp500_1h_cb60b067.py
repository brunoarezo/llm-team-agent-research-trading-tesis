import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_tendencia": (30, 150, "int"),
    "ventana_banda": (10, 50, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ventana_tendencia, ventana_banda, k_banda, hold_max):
    close = df["close"]

    sma_tendencia = close.rolling(ventana_tendencia).mean()
    sma_banda = close.rolling(ventana_banda).mean()
    returns = close.pct_change()
    std_banda = returns.rolling(ventana_banda).std()
    banda_inferior = sma_banda - k_banda * std_banda * close

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["sma_banda"] = sma_banda
    out["std_banda"] = std_banda
    out["banda_inferior"] = banda_inferior
    out["tendencia_intacta"] = close > sma_tendencia
    out["por_debajo_banda"] = close < banda_inferior
    out["cierre_descendente"] = close < close.shift(1)

    return out


def generate_signals(df, ventana_tendencia, ventana_banda, k_banda, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_tendencia, ventana_banda, k_banda, hold_max)

    entries = (
        ind["tendencia_intacta"]
        & ind["por_debajo_banda"]
        & ind["cierre_descendente"]
    ).fillna(False)

    exit_condicion = (close > ind["sma_banda"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    exit_cond_arr = exit_condicion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if exit_cond_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entries_arr[i] and not exits_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits