import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 40, "int"),
    "don_salida": (4, 20, "int"),
    "act_n": (10, 40, "int"),
    "k_act": (1.0, 2.5, "float"),
    "k_stop": (1.5, 5.0, "float"),
}


def indicators(df, don_n, don_salida, act_n, k_act, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Canal de Donchian de entrada: máximo de los don_n cierres previos (excluye la barra actual)
    donchian_entrada = close.shift(1).rolling(window=don_n, min_periods=don_n).max()

    # Canal de Donchian de salida: mínimo de los don_salida cierres previos (excluye la barra actual)
    donchian_salida = close.shift(1).rolling(window=don_salida, min_periods=don_salida).min()

    # Media de volumen (actividad de tics) calculada hasta t-1
    volumen_medio = volume.shift(1).rolling(window=act_n, min_periods=act_n).mean()
    umbral_actividad = k_act * volumen_medio

    # ATR de don_n barras, usando solo información hasta la barra actual (para uso en t-1 al fijar el stop)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.shift(1).rolling(window=don_n, min_periods=don_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_entrada"] = donchian_entrada
    out["donchian_salida"] = donchian_salida
    out["volumen_medio"] = volumen_medio
    out["umbral_actividad"] = umbral_actividad
    out["atr"] = atr
    return out


def generate_signals(df, don_n, don_salida, act_n, k_act, k_stop):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, don_n, don_salida, act_n, k_act, k_stop)
    donchian_entrada = ind["donchian_entrada"]
    donchian_salida = ind["donchian_salida"]
    umbral_actividad = ind["umbral_actividad"]
    atr_entrada = ind["atr"]

    ruptura_alcista = close > donchian_entrada
    expansion_actividad = volume > umbral_actividad
    entries = (ruptura_alcista & expansion_actividad).fillna(False)

    # Nivel de stop fijado en la barra de entrada: precio_entrada - k_stop * ATR(en la entrada)
    stop_nivel = pd.Series(np.nan, index=df.index)
    en_posicion = False
    precio_entrada = np.nan
    stop_actual = np.nan

    exits = pd.Series(False, index=df.index)

    idx = df.index
    close_vals = close.values
    donchian_salida_vals = donchian_salida.values
    entries_vals = entries.values
    atr_vals = atr_entrada.values

    for i in range(len(idx)):
        if not en_posicion:
            if entries_vals[i]:
                en_posicion = True
                precio_entrada = close_vals[i]
                atr_en_entrada = atr_vals[i]
                if np.isnan(atr_en_entrada):
                    stop_actual = -np.inf
                else:
                    stop_actual = precio_entrada - k_stop * atr_en_entrada
        else:
            salida_canal = (not np.isnan(donchian_salida_vals[i])) and close_vals[i] < donchian_salida_vals[i]
            salida_stop = close_vals[i] < stop_actual
            if salida_canal or salida_stop:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan
                stop_actual = np.nan

    return entries, exits