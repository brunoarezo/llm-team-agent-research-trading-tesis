import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (6, 14, "int"),
    "m": (10, 18, "int"),
}

_COLCHON = 0.6  # constante de colchon fija (ATR), no se optimiza


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, k, m):
    close = df["close"]

    # Techo de los cierres de las k barras YA CERRADAS (excluye la barra actual)
    techo_k = close.shift(1).rolling(window=k, min_periods=k).max()

    # ATR14: media del rango verdadero de las 14 barras que terminan en la
    # barra anterior (ventana fija, rezagada una barra, independiente de k y m)
    tr = _true_range(df)
    atr14 = tr.rolling(window=14, min_periods=14).mean().shift(1)

    colchon = _COLCHON * atr14

    nivel_superior = techo_k + colchon

    out = pd.DataFrame(index=df.index)
    out["techo_k"] = techo_k
    out["atr14"] = atr14
    out["colchon"] = colchon
    out["nivel_superior"] = nivel_superior
    return out


def generate_signals(df, k, m):
    close = df["close"]
    n = len(df)

    ind = indicators(df, k, m)
    techo_k = ind["techo_k"]
    atr14 = ind["atr14"]
    nivel_superior = ind["nivel_superior"]

    hora = df.index.hour
    barra_operable = hora.isin([8, 12, 16, 20])

    cond_ruptura = (close > nivel_superior) & barra_operable & techo_k.notna() & atr14.notna()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    duracion_salida = int(min(max(k, 4), 10))

    en_posicion = False
    barras_desde_entrada = 0
    nivel_e = np.nan
    # contador de dormancia: cuenta TODAS las barras transcurridas, incluidas
    # las que hay posicion abierta (ingrediente clave de la idea)
    barras_desde_ultima_senal = m  # permite entrar desde el inicio si se cumplen condiciones

    close_vals = close.values
    cond_ruptura_vals = cond_ruptura.values
    barra_operable_vals = np.asarray(barra_operable)
    atr14_vals = atr14.values

    for i in range(n):
        if en_posicion:
            barras_desde_entrada += 1
            salida_nivel = (not np.isnan(nivel_e)) and (not np.isnan(atr14_vals[i])) and \
                (close_vals[i] < nivel_e - _COLCHON * atr14_vals[i])
            salida_tiempo = barras_desde_entrada >= duracion_salida
            if (salida_nivel or salida_tiempo) and barra_operable_vals[i]:
                exits[i] = True
                en_posicion = False
                barras_desde_entrada = 0
                nivel_e = np.nan
                # la barra de salida tambien cuenta en la dormancia
                barras_desde_ultima_senal += 1
                continue
            # mientras hay posicion abierta, esta barra cuenta para dormancia
            barras_desde_ultima_senal += 1
            continue

        # sin posicion abierta
        if cond_ruptura_vals[i] and (barras_desde_ultima_senal >= m):
            entries[i] = True
            en_posicion = True
            barras_desde_entrada = 0
            nivel_e = techo_k.values[i]
            barras_desde_ultima_senal = 0
        else:
            barras_desde_ultima_senal += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits