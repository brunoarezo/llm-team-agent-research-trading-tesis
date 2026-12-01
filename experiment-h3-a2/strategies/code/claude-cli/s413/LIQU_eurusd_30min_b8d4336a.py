import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 8, "int"),
    "pct_vol": (0.5, 0.95, "float"),
    "umbral_atr": (0.5, 3.0, "float"),
    "hold_max": (2, 12, "int"),
}

HORA_INICIO = 13
HORA_FIN = 18


def _atr(df, periodo=48):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, n_barras, pct_vol, umbral_atr, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bajista = (close < open_).astype(int)
    # cuenta de barras bajistas consecutivas terminando en la barra actual
    racha = bajista.groupby((bajista != bajista.shift()).cumsum()).cumsum()
    racha = racha.where(bajista == 1, 0)

    secuencia_completa = racha >= n_barras

    vol_ventana = volume.rolling(n_barras, min_periods=n_barras).sum()

    # percentil del volumen de la ventana actual contra las últimas 500 ventanas
    def rank_pct(s):
        if len(s) < 2:
            return np.nan
        actual = s.iloc[-1]
        return (s <= actual).mean()

    vol_percentil = vol_ventana.rolling(500, min_periods=n_barras).apply(
        rank_pct, raw=False
    )

    atr = _atr(df, 48)

    max_previo = df["high"].rolling(n_barras, min_periods=n_barras).max().shift(1)
    min_secuencia = df["low"].rolling(n_barras, min_periods=n_barras).min()
    caida_abs = max_previo - min_secuencia
    caida_en_atr = caida_abs / atr

    hora = df.index.hour
    en_ventana = pd.Series(
        (hora >= HORA_INICIO) & (hora < HORA_FIN), index=df.index
    )

    punto_medio = min_secuencia + (max_previo - min_secuencia) / 2.0
    stop_nivel = min_secuencia - umbral_atr * atr

    out = pd.DataFrame(
        {
            "racha_bajista": racha,
            "secuencia_completa": secuencia_completa.astype(float),
            "vol_ventana": vol_ventana,
            "vol_percentil": vol_percentil,
            "atr": atr,
            "max_previo": max_previo,
            "min_secuencia": min_secuencia,
            "caida_abs": caida_abs,
            "caida_en_atr": caida_en_atr,
            "en_ventana_horaria": en_ventana.astype(float),
            "punto_medio_recuperacion": punto_medio,
            "stop_nivel": stop_nivel,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_barras, pct_vol, umbral_atr, hold_max):
    ind = indicators(df, n_barras, pct_vol, umbral_atr, hold_max)
    close = df["close"]

    cond_secuencia = ind["secuencia_completa"] == 1.0
    cond_volumen = ind["vol_percentil"] >= pct_vol
    cond_caida = ind["caida_en_atr"] >= umbral_atr
    cond_hora = ind["en_ventana_horaria"] == 1.0

    señal_entrada = cond_secuencia & cond_volumen & cond_caida & cond_hora
    señal_entrada = señal_entrada.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    en_posicion = False
    barras_en_posicion = 0
    punto_medio_objetivo = np.nan
    stop_objetivo = np.nan

    close_vals = close.values
    high_vals = df["high"].values
    low_vals = df["low"].values
    señal_vals = señal_entrada.values
    punto_medio_vals = ind["punto_medio_recuperacion"].values
    stop_vals = ind["stop_nivel"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida = False
            # (1) recuperación del punto medio
            if not np.isnan(punto_medio_objetivo) and high_vals[i] >= punto_medio_objetivo:
                salida = True
            # (2) tiempo máximo de retención
            if barras_en_posicion >= hold_max:
                salida = True
            # (3) stop por nueva caída
            if not np.isnan(stop_objetivo) and low_vals[i] <= stop_objetivo:
                salida = True

            if salida:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                punto_medio_objetivo = np.nan
                stop_objetivo = np.nan
            continue

        # solo evaluar nueva entrada si no estamos en posición
        if i > 0 and señal_vals[i - 1]:
            pm = punto_medio_vals[i - 1]
            st = stop_vals[i - 1]
            if not np.isnan(pm) and not np.isnan(st):
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
                punto_medio_objetivo = pm
                stop_objetivo = st

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits