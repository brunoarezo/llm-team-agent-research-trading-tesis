import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_med": (10, 60, "int"),
    "umbral_exp": (1.2, 3.5, "float"),
    "quintil_pos": (0.1, 0.4, "float"),
    "objetivo_atr": (0.5, 4.0, "float"),
    "hold_max": (3, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_med, umbral_exp, quintil_pos, objetivo_atr, hold_max):
    tr = _true_range(df)
    med_tr = tr.rolling(n_med, min_periods=n_med).median()
    ratio_exp = tr / med_tr

    rango = df["high"] - df["low"]
    rango_safe = rango.replace(0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / rango_safe

    atr14 = tr.rolling(14, min_periods=14).mean()

    choque = (ratio_exp > umbral_exp) & (pos_cierre <= quintil_pos)
    # confirmación de agotamiento: la barra siguiente no extiende el choque
    no_extiende = df["close"] > df["low"].shift(1)
    confirmado = choque.shift(1).fillna(False) & no_extiende

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["mediana_tr"] = med_tr
    out["ratio_expansion"] = ratio_exp
    out["pos_cierre_choque"] = pos_cierre
    out["atr14"] = atr14
    out["choque_detectado"] = choque
    out["confirmado_agotamiento"] = confirmado
    return out


def generate_signals(df, n_med, umbral_exp, quintil_pos, objetivo_atr, hold_max):
    ind = indicators(df, n_med, umbral_exp, quintil_pos, objetivo_atr, hold_max)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    choque = ind["choque_detectado"].to_numpy()
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr14 = ind["atr14"].to_numpy()

    en_posicion = False
    idx_entrada = -1
    precio_entrada = np.nan
    stop_nivel = np.nan
    objetivo_nivel = np.nan
    barras_en_pos = 0

    # Recorremos secuencialmente: t es la barra de choque, t+1 confirma
    # agotamiento (no extiende el mínimo de t), entrada en apertura de t+2.
    for t in range(n):
        if en_posicion:
            barras_en_pos += 1
            salida = False
            if close[t] >= objetivo_nivel:
                salida = True
            elif close[t] < stop_nivel:
                salida = True
            elif barras_en_pos >= hold_max:
                salida = True
            if salida:
                exits.iloc[t] = True
                en_posicion = False
                idx_entrada = -1
                barras_en_pos = 0
            continue

        # Buscamos si la barra t es t+2 de algún choque previo confirmado.
        t_choque = t - 2
        if t_choque < 0:
            continue
        if not choque[t_choque]:
            continue
        t_conf = t_choque + 1
        if t_conf >= n or t_conf > t - 1:
            continue
        if np.isnan(low[t_choque]):
            continue
        # confirmación de agotamiento: barra t_conf cierra por encima del
        # minimo de la barra de choque
        if not (close[t_conf] > low[t_choque]):
            continue
        if np.isnan(atr14[t_conf]):
            continue

        entries.iloc[t] = True
        en_posicion = True
        idx_entrada = t
        precio_entrada = df["open"].iloc[t]
        stop_nivel = low[t_choque]
        objetivo_nivel = precio_entrada + objetivo_atr * atr14[t_conf]
        barras_en_pos = 0

    return entries, exits