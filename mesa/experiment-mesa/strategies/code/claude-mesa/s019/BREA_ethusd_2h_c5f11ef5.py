import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_nivel": (20, 150, "int"),
    "colchon": (0.02, 0.25, "float"),
    "objetivo": (0.2, 1.5, "float"),
}


def indicators(df, ventana_nivel, colchon, objetivo):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Ventana cerrada explícitamente de t-ventana_nivel a t-1, ambos inclusive.
    # shift(1) excluye la barra actual; rolling(ventana_nivel) sobre la serie
    # desplazada toma exactamente esas ventana_nivel barras anteriores.
    N = high.shift(1).rolling(window=ventana_nivel, min_periods=ventana_nivel).max()
    S = low.shift(1).rolling(window=ventana_nivel, min_periods=ventana_nivel).min()
    R = N - S

    umbral_entrada = N + colchon * R
    conquista_fresca = close.shift(1) <= N

    out = pd.DataFrame(index=df.index)
    out["N"] = N
    out["S"] = S
    out["R"] = R
    out["umbral_entrada"] = umbral_entrada
    out["conquista_fresca"] = conquista_fresca.astype(float)
    out["objetivo_r"] = objetivo * R
    return out


def generate_signals(df, ventana_nivel, colchon, objetivo):
    ind = indicators(df, ventana_nivel, colchon, objetivo)
    close = df["close"]
    N = ind["N"]
    R = ind["R"]
    umbral_entrada = ind["umbral_entrada"]
    conquista_fresca = ind["conquista_fresca"].astype(bool)

    hora = df.index.hour
    hora_prohibida = pd.Series((hora == 0) | (hora == 22), index=df.index)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_entrada_base = (
        (close > umbral_entrada)
        & conquista_fresca
        & (~hora_prohibida)
        & N.notna()
        & R.notna()
        & (R > 0)
    )

    TENENCIA_MAX = 18

    pos_abierta = False
    entrada_idx = None
    precio_entrada = None
    r_congelado = None

    cond_arr = cond_entrada_base.to_numpy()
    close_arr = close.to_numpy()
    hora_prohibida_arr = hora_prohibida.to_numpy()

    i = 0
    while i < n_bars:
        if not pos_abierta:
            if cond_arr[i]:
                entries.iloc[i] = True
                pos_abierta = True
                entrada_idx = i
                precio_entrada = close_arr[i]
                r_congelado = R.iloc[i]
        else:
            objetivo_precio = precio_entrada + objetivo * r_congelado
            barras_transcurridas = i - entrada_idx
            toco_objetivo = close_arr[i] >= objetivo_precio
            cumplio_tenencia = barras_transcurridas >= TENENCIA_MAX

            if toco_objetivo or cumplio_tenencia:
                if not hora_prohibida_arr[i]:
                    exits.iloc[i] = True
                    pos_abierta = False
                    entrada_idx = None
                    precio_entrada = None
                    r_congelado = None
                else:
                    # Posterga el cierre hasta la siguiente barra con hora permitida.
                    j = i + 1
                    while j < n_bars and hora_prohibida_arr[j]:
                        j += 1
                    if j < n_bars:
                        exits.iloc[j] = True
                        pos_abierta = False
                        entrada_idx = None
                        precio_entrada = None
                        r_congelado = None
                        i = j
                    else:
                        # No queda barra válida para cerrar; se mantiene abierta
                        # hasta el final de la serie (no hay datos futuros que usar).
                        break
        i += 1

    return entries, exits