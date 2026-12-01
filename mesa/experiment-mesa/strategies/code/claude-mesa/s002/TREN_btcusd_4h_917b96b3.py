import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_max": (20, 100, "int"),
    "banda_atr": (0.2, 1.0, "float"),
    "n_hold": (2, 8, "int"),
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def indicators(df, n_max, banda_atr, n_hold):
    close = df["close"]
    atr14 = _atr(df, 14)

    # Maximo de los n_max cierres ANTERIORES (excluye la barra actual)
    max_prev = close.shift(1).rolling(window=n_max, min_periods=n_max).max()

    banda_entrada = max_prev - banda_atr * atr14
    banda_salida = max_prev - 3.0 * banda_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["max_prev"] = max_prev
    out["banda_entrada"] = banda_entrada
    out["banda_salida"] = banda_salida
    out["dist_al_maximo"] = close - max_prev
    return out


def generate_signals(df, n_max, banda_atr, n_hold):
    close = df["close"]
    ind = indicators(df, n_max, banda_atr, n_hold)

    atr14 = ind["atr14"]
    banda_entrada = ind["banda_entrada"]
    banda_salida = ind["banda_salida"]

    close_prev = close.shift(1)
    sube = close > close_prev

    cond_entrada_base = (close >= banda_entrada) & sube & atr14.notna() & banda_entrada.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    entrada_atr = np.nan
    entrada_precio = np.nan
    salida_fue_por_stop = False

    valores_close = close.values
    valores_cond = cond_entrada_base.values
    valores_atr = atr14.values
    valores_banda_salida = banda_salida.values

    for i in range(n):
        if not en_posicion:
            # No se abre en la primera barra (no hay datos previos suficientes)
            if i == 0:
                continue
            puede_entrar = valores_cond[i]
            if salida_fue_por_stop:
                # tras stop no se reentra en la barra siguiente inmediata
                salida_fue_por_stop = False
                puede_entrar = False
            if puede_entrar:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                entrada_precio = valores_close[i]
                entrada_atr = valores_atr[i]
        else:
            barras_en_posicion += 1
            salir = False
            es_stop = False

            precio_actual = valores_close[i]

            # (1) tiempo
            if barras_en_posicion >= n_hold:
                salir = True

            # (2) stop duro
            if not np.isnan(entrada_atr) and precio_actual < (entrada_precio - 3.0 * entrada_atr):
                salir = True
                es_stop = True

            # (3) despegue del maximo
            bs = valores_banda_salida[i]
            if not np.isnan(bs) and precio_actual < bs:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                entrada_atr = np.nan
                entrada_precio = np.nan
                salida_fue_por_stop = es_stop

    return entries, exits