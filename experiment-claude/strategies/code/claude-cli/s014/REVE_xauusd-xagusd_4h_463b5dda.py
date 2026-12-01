import numpy as np
import pandas as pd

# Estrategia de reversion del spread oro/plata (par XAUUSD / XAGUSD, 4h)
#
# Se opera la log-ratio (log-spread) entre oro y plata. Cuando la plata
# sobredispara frente al oro (spread anormalmente bajo -> z muy negativo) se
# entra LARGO el spread (compra XAUUSD, vende XAGUSD). Cuando la plata
# sobredispara a la baja frente al oro (spread anormalmente alto -> z muy
# positivo) se entra CORTO el spread (vende XAUUSD, compra XAGUSD). La
# posicion se cierra por reversion a la media (cruce de cero), por ruptura
# del regimen (|z| > z_stop) o por tiempo maximo en mercado (max_hold barras).

PARAM_SPACE = {
    "ventana": (40, 200, "int"),      # ventana de la media/desv. movil del log-spread (barras de 4h)
    "z_entrada": (0.5, 2.5, "float"), # umbral de z-score para entrar en la dislocacion
    "z_stop": (2.5, 5.0, "float"),    # umbral de z-score para salir por ruptura de regimen
    "max_hold": (20, 100, "int"),     # maximo de barras de 4h en posicion
}


def _marco_comun(df_a, df_b):
    """Alinea los dos marcos por indice (barras cerradas comunes), en orden cronologico."""
    idx = df_a.index.intersection(df_b.index).sort_values()
    return idx, df_a.loc[idx], df_b.loc[idx]


def indicators(df_a, df_b, ventana, z_entrada, z_stop, max_hold):
    idx, a, b = _marco_comun(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    spread = log_a - log_b
    media_spread = spread.rolling(window=ventana, min_periods=ventana).mean()
    std_spread = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media_spread) / std_spread

    out = pd.DataFrame(
        {
            "log_xauusd": log_a,
            "log_xagusd": log_b,
            "spread": spread,
            "media_spread": media_spread,
            "std_spread": std_spread,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_stop, max_hold):
    idx, a, b = _marco_comun(df_a, df_b)
    ind = indicators(df_a, df_b, ventana, z_entrada, z_stop, max_hold)
    z_vals = ind["zscore"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # Maquina de estados secuencial: en cada barra solo se toma UNA accion
    # (entrada si estaba plano, o evaluacion de salida si habia posicion),
    # usando exclusivamente el z-score de la barra actual y de barras pasadas.
    # Esto garantiza que las cuatro series sean mutuamente excluyentes y que
    # no se use informacion futura.
    state = 0       # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_entrada:
                entradas_largo[i] = True
                state = 1
                entry_i = i
            elif zi > z_entrada:
                entradas_corto[i] = True
                state = -1
                entry_i = i

        elif state == 1:
            held = i - entry_i
            if zi >= 0.0 or zi <= -z_stop or held >= max_hold:
                salidas_largo[i] = True
                state = 0
                entry_i = -1

        elif state == -1:
            held = i - entry_i
            if zi <= 0.0 or zi >= z_stop or held >= max_hold:
                salidas_corto[i] = True
                state = 0
                entry_i = -1

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto