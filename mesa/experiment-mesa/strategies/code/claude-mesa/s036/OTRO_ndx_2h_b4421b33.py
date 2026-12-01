import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (15, 50, "int"),
    "x": (0.01, 0.15, "float"),
    "hold": (4, 30, "int"),
}


def indicators(df, k, x, hold):
    base_alta = df["high"].shift(1).rolling(window=k, min_periods=k).max()
    base_baja = df["low"].shift(1).rolling(window=k, min_periods=k).min()
    ancho = base_alta - base_baja
    umbral_entrada = base_baja - x * ancho

    out = pd.DataFrame(index=df.index)
    out["base_alta"] = base_alta
    out["base_baja"] = base_baja
    out["ancho"] = ancho
    out["umbral_entrada"] = umbral_entrada
    return out


def generate_signals(df, k, x, hold):
    ind = indicators(df, k, x, hold)
    base_baja = ind["base_baja"]
    umbral_entrada = ind["umbral_entrada"]

    hora_broker = df.index.hour
    hora_valida = hora_broker != 0

    cond_entrada = (df["close"] < umbral_entrada) & umbral_entrada.notna() & hora_valida

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close = df["close"].to_numpy()
    base_baja_arr = base_baja.to_numpy()
    cond_entrada_arr = cond_entrada.to_numpy()
    hora_arr = hora_broker.to_numpy()

    posicion_abierta = False
    idx_entrada = -1
    suelo_objetivo = np.nan
    pendiente_salida = False

    i = 0
    while i < n:
        if not posicion_abierta and not pendiente_salida:
            if cond_entrada_arr[i]:
                entries[i] = True
                posicion_abierta = True
                idx_entrada = i
                suelo_objetivo = base_baja_arr[i]
        elif posicion_abierta:
            barras_desde_entrada = i - idx_entrada
            reconquista = (not np.isnan(suelo_objetivo)) and (close[i] >= suelo_objetivo)
            limite_tiempo = barras_desde_entrada >= hold
            if reconquista or limite_tiempo:
                if hora_arr[i] == 0:
                    pendiente_salida = True
                else:
                    exits[i] = True
                    posicion_abierta = False
                    idx_entrada = -1
                    suelo_objetivo = np.nan
        elif pendiente_salida:
            exits[i] = True
            posicion_abierta = False
            pendiente_salida = False
            idx_entrada = -1
            suelo_objetivo = np.nan
        i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits