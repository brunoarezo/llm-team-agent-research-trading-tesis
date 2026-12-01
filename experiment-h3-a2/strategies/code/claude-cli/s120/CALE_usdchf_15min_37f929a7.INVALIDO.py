import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_roll": (18, 23, "int"),     # hora UTC de la barra de corte del rollover (17:00 ET cae entre 21-22 UTC según DST)
    "k_ref": (5, 30, "int"),          # nº de ocurrencias previas de esa misma hora usadas como referencia de rango típico
    "umbral": (1.0, 3.0, "float"),    # nº de rangos-típicos que debe caer el retorno de la barra de corte
    "exp_min": (0.5, 2.5, "float"),   # rango mínimo (en rangos-típicos) para confirmar vacío de liquidez
    "hold_bars": (2, 20, "int"),      # barras de 15min máximas en la posición antes de salir por tiempo
}


def indicators(df, hora_roll, k_ref, umbral, exp_min, hold_bars):
    """
    Valores continuos intermedios para diagnosticar la estrategia.

    - rango: high-low de cada barra.
    - retorno: close-open de cada barra (mismas unidades que rango).
    - is_roll_bar: True en la barra que abre exactamente a `hora_roll`:00 UTC.
    - rango_ref_mediana: mediana del rango de las k_ref barras de corte
      ANTERIORES (mismo hueco horario, días previos), solo definida en las
      propias barras de corte. Se calcula con shift(1) antes del rolling
      para no incluir la barra actual.
    - rango_norm / retorno_norm: rango/retorno de la barra de corte
      normalizados por esa mediana. Solo tienen valor en barras de corte.
    - prev_close: close de la barra anterior (de cualquier barra).
    - target_close: prev_close, pero solo en la barra de corte (nivel de
      referencia que debe recuperar el precio para la salida anticipada).
    """
    idx = df.index
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]

    rango = h - l
    retorno = c - o

    is_roll_bar = pd.Series(
        (idx.hour == hora_roll) & (idx.minute == 0), index=idx
    )

    # Serie compacta solo con los rangos de las barras de corte, en orden
    # cronológico. shift(1) + rolling(k_ref) => mediana de las k_ref barras
    # de corte estrictamente anteriores a la actual (sin mirar el futuro).
    rango_en_corte = rango.loc[is_roll_bar]
    mediana_previa = (
        rango_en_corte.shift(1).rolling(window=k_ref, min_periods=k_ref).median()
    )

    rango_ref_mediana = pd.Series(np.nan, index=idx)
    rango_ref_mediana.loc[mediana_previa.index] = mediana_previa.values
    ref_no_cero = rango_ref_mediana.replace(0, np.nan)

    rango_norm = rango / ref_no_cero
    retorno_norm = retorno / ref_no_cero

    prev_close = c.shift(1)
    target_close = pd.Series(np.nan, index=idx)
    target_close.loc[is_roll_bar] = prev_close.loc[is_roll_bar]

    out = pd.DataFrame(index=idx)
    out["rango"] = rango
    out["retorno"] = retorno
    out["is_roll_bar"] = is_roll_bar
    out["rango_ref_mediana"] = rango_ref_mediana
    out["rango_norm"] = rango_norm
    out["retorno_norm"] = retorno_norm
    out["prev_close"] = prev_close
    out["target_close"] = target_close
    return out


def generate_signals(df, hora_roll, k_ref, umbral, exp_min, hold_bars):
    """
    Entradas: en la barra siguiente a una barra de corte que muestre un
    vacío de liquidez a la baja (retorno_norm < -umbral) confirmado por
    rango amplio (rango_norm > exp_min).

    Salidas: hold_bars barras después de la entrada, o antes si el close
    recupera el close de la barra previa a la barra de corte.
    """
    ind = indicators(df, hora_roll, k_ref, umbral, exp_min, hold_bars)

    condicion_vacio = (ind["retorno_norm"] < -umbral) & (ind["rango_norm"] > exp_min)
    condicion_vacio = condicion_vacio.fillna(False)

    # Causal: la señal detectada al cierre de la barra de corte (t) se
    # traslada a la barra siguiente (t+1), que es donde se ejecuta.
    entrada_candidata = condicion_vacio.shift(1).fillna(False)
    nivel_objetivo = ind["target_close"].shift(1)

    close = df["close"].to_numpy()
    entrada_vals = entrada_candidata.to_numpy()
    objetivo_vals = nivel_objetivo.to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    objetivo_actual = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            recuperado = (not np.isnan(objetivo_actual)) and (close[i] >= objetivo_actual)
            agotado = barras_en_posicion >= hold_bars
            if recuperado or agotado:
                exits.iat[i] = True
                en_posicion = False
                barras_en_posicion = 0
                objetivo_actual = np.nan
        else:
            if entrada_vals[i]:
                entries.iat[i] = True
                en_posicion = True
                barras_en_posicion = 0
                objetivo_actual = objetivo_vals[i]

    return entries, exits