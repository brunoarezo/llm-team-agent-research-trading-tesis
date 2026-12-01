import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 40, "int"),
    "frac_edad": (0.05, 0.5, "float"),
    "salida_barras": (1, 8, "int"),
}


def indicators(df, n_canal, frac_edad, salida_barras):
    high = df["high"]
    close = df["close"]

    # Techo del canal: maximo de los n_canal highs ANTERIORES (excluye la barra actual)
    prev_high = high.shift(1)
    techo = prev_high.rolling(window=n_canal, min_periods=n_canal).max()

    # Edad del techo: cuantas barras atras (dentro de la ventana) se formo ese maximo.
    # idxmax de rolling devuelve la posicion relativa (0 = la mas antigua de la ventana
    # si hay empate rolling.apply con raw=True toma el primer maximo encontrado).
    def _edad_del_maximo(arr):
        # arr son los n_canal valores de prev_high dentro de la ventana, en orden temporal
        # (arr[0] = mas antiguo, arr[-1] = mas reciente = barra actual-1)
        pos_max = np.argmax(arr[::-1])  # desde el mas reciente hacia atras
        return float(pos_max + 1)  # +1: distancia en barras hasta la barra formadora

    edad = prev_high.rolling(window=n_canal, min_periods=n_canal).apply(
        _edad_del_maximo, raw=True
    )

    umbral_edad = frac_edad * n_canal

    out = pd.DataFrame(index=df.index)
    out["techo"] = techo
    out["edad"] = edad
    out["umbral_edad"] = umbral_edad
    out["ruptura"] = close > techo
    return out


def generate_signals(df, n_canal, frac_edad, salida_barras):
    close = df["close"]
    ind = indicators(df, n_canal, frac_edad, salida_barras)

    techo = ind["techo"]
    edad = ind["edad"]
    umbral_edad = frac_edad * n_canal

    entries = (close > techo) & (edad >= umbral_edad) & techo.notna() & edad.notna()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    techo_arr = techo.to_numpy()

    en_posicion_hasta = -1  # indice hasta el cual ya hay una posicion abierta cubierta

    for i in entry_idx:
        if i <= en_posicion_hasta:
            # ya estamos dentro de una operacion abierta por una entrada anterior;
            # no se solapan posiciones nuevas mientras una esta activa
            continue

        nivel_roto = techo_arr[i]
        limite_tiempo = min(i + salida_barras, n - 1)
        salida_idx = limite_tiempo  # por defecto, sale por tiempo

        for j in range(i + 1, limite_tiempo + 1):
            if close_arr[j] < nivel_roto:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True
        en_posicion_hasta = salida_idx

    return entries, exits