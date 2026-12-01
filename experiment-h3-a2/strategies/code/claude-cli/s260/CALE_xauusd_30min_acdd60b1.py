import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 20, "int"),        # hora (0-23) del inicio de la ventana pre-fixing
    "k_prev": (2, 10, "int"),              # nro de barras de 30min para medir el retorno previo
    "n_ma": (5, 30, "int"),                # periodo de la media movil de debilidad
    "hold_bars": (1, 8, "int"),            # barras que se mantiene la posicion tras entrar
    "umbral_debilidad": (0.0, 1.0, "float"),  # retorno minimo (en %) exigido para considerar "debilidad"
}


def indicators(df, hora_entrada, k_prev, n_ma, hold_bars, umbral_debilidad):
    close = df["close"]

    # Retorno acumulado de las k_prev barras anteriores (causal: solo usa close[t] y close[t-k_prev])
    ret_k = close.pct_change(k_prev) * 100.0

    # Media movil de n_ma barras (causal: rolling estandar, sin center)
    ma_n = close.rolling(window=n_ma, min_periods=n_ma).mean()

    # Distancia del cierre respecto a su media (positivo = por encima, negativo = por debajo)
    dist_ma = close - ma_n

    hour = df.index.hour
    is_fix_hour = pd.Series(hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_k_pct"] = ret_k
    out["ma_n"] = ma_n
    out["dist_ma"] = dist_ma
    out["is_fix_hour"] = is_fix_hour.astype(float)
    out["umbral_debilidad"] = umbral_debilidad

    return out


def generate_signals(df, hora_entrada, k_prev, n_ma, hold_bars, umbral_debilidad):
    ind = indicators(df, hora_entrada, k_prev, n_ma, hold_bars, umbral_debilidad)

    ret_k = ind["ret_k_pct"]
    dist_ma = ind["dist_ma"]
    is_fix_hour = ind["is_fix_hour"] > 0.5

    # Condicion de debilidad: retorno previo negativo (mas alla del umbral) y cierre por debajo de su media
    weak_return = ret_k < -umbral_debilidad
    below_ma = dist_ma < 0

    condiciones_validas = ret_k.notna() & dist_ma.notna()

    entries = is_fix_hour & weak_return & below_ma & condiciones_validas
    entries = entries.fillna(False)

    # Salida fija: hold_bars barras despues de cada entrada (cierre de la ventana del fixing)
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits