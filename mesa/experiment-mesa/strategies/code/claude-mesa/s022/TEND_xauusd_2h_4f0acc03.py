import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (5, 30, "int"),
    "m": (15, 60, "int"),
}

def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, k, m):
    close = df["close"]

    # Techo de cierres: maximo de los k cierres YA cerrados anteriores
    # (shift(1) para excluir la barra actual, luego rolling de k)
    techo_k = close.shift(1).rolling(window=k, min_periods=k).max()

    # ATR de ventana FIJA de 60 barras, rezagado una barra, independiente de k y m
    tr = _true_range(df)
    atr60 = tr.rolling(window=60, min_periods=60).mean().shift(1)

    nivel_superior = techo_k + 0.5 * atr60
    nivel_inferior = techo_k - 0.5 * atr60

    hora = df.index.hour
    horas_validas = hora.isin([10, 12, 14, 16, 18, 20])

    cruce_bruto = (close > nivel_superior) & horas_validas

    out = pd.DataFrame(index=df.index)
    out["techo_k"] = techo_k
    out["atr60"] = atr60
    out["nivel_superior"] = nivel_superior
    out["nivel_inferior"] = nivel_inferior
    out["hora"] = hora
    out["horas_validas"] = horas_validas
    out["cruce_bruto"] = cruce_bruto
    return out


def generate_signals(df, k, m):
    close = df["close"]
    n = len(df)

    ind = indicators(df, k, m)
    techo_k = ind["techo_k"]
    atr60 = ind["atr60"]
    nivel_superior = ind["nivel_superior"]
    hora = ind["hora"].to_numpy()
    cruce_bruto = ind["cruce_bruto"].to_numpy()

    valid_level = techo_k.notna().to_numpy() & atr60.notna().to_numpy()

    tenencia_max = max(12, min(40, round(1.5 * k)))

    close_arr = close.to_numpy()
    nivel_sup_arr = nivel_superior.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_desde_cruce_valido = np.inf  # cuenta barras desde el ultimo cruce bruto valido (dormancia)
    nivel_e = np.nan
    atr_e = np.nan
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            # condicion de salida (a): perdida del nivel
            cond_a = valid_level[i] and (close_arr[i] < (nivel_e - 0.5 * atr_e))
            # condicion de salida (b): tiempo maximo
            cond_b = barras_en_posicion >= tenencia_max
            quiere_salir = cond_a or cond_b

            if quiere_salir:
                if hora[i] != 0:
                    exits[i] = True
                    en_posicion = False
                    barras_en_posicion = 0
                # si es la barra de las 00:00, se posterga a la siguiente barra operable
                else:
                    pass  # se revisa de nuevo en la siguiente iteracion
            else:
                # si ya se decidio salir previamente pero cayo en barra de 00:00
                pass

            # si seguimos en posicion pero ya se habia marcado intencion de salida
            # en una barra de 00:00 anterior, forzamos salida en la primera barra operable
            if en_posicion and hora[i] != 0:
                # revisar si la condicion de salida se cumplio en alguna barra previa de 00:00
                # (gestionado via bandera 'salida_pendiente')
                pass

            # actualizar dormancia aunque haya posicion abierta
            if valid_level[i]:
                if cruce_bruto[i]:
                    barras_desde_cruce_valido = 0
                else:
                    barras_desde_cruce_valido += 1
            continue

        # sin posicion: actualizar dormancia y evaluar entrada
        if not valid_level[i]:
            continue

        if cruce_bruto[i]:
            dormancia_cumplida = barras_desde_cruce_valido > m
            if dormancia_cumplida:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_e = techo_k.iloc[i]
                atr_e = atr60.iloc[i]
            barras_desde_cruce_valido = 0
        else:
            barras_desde_cruce_valido += 1

    # Segunda pasada para manejar correctamente la postergacion de salida
    # en barras de las 00:00: reconstruimos con bandera explicita de salida pendiente.
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    en_posicion = False
    salida_pendiente = False
    barras_desde_cruce_valido = np.inf
    nivel_e = np.nan
    atr_e = np.nan
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1

            if not salida_pendiente:
                cond_a = valid_level[i] and (close_arr[i] < (nivel_e - 0.5 * atr_e))
                cond_b = barras_en_posicion >= tenencia_max
                if cond_a or cond_b:
                    salida_pendiente = True

            if salida_pendiente and hora[i] != 0:
                exits[i] = True
                en_posicion = False
                salida_pendiente = False
                barras_en_posicion = 0

            if valid_level[i]:
                if cruce_bruto[i]:
                    barras_desde_cruce_valido = 0
                else:
                    barras_desde_cruce_valido += 1
            continue

        if not valid_level[i]:
            continue

        if cruce_bruto[i]:
            dormancia_cumplida = barras_desde_cruce_valido > m
            if dormancia_cumplida:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_e = techo_k.iloc[i]
                atr_e = atr60.iloc[i]
            barras_desde_cruce_valido = 0
        else:
            barras_desde_cruce_valido += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s