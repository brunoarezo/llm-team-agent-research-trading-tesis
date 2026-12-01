import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_pos": (0.05, 0.30, "float"),    # posición en el rango semanal (decil inferior)
    "k_sem": (0.5, 3.0, "float"),           # umbral en desviaciones típicas del retorno semanal
    "n_vol": (4, 26, "int"),                # nº de semanas para estimar la volatilidad semanal histórica
    "hold_bars": (2, 20, "int"),            # barras de 4h que se mantiene la posición
    "umbral_salida": (0.40, 0.65, "float"), # posición en rango que dispara salida anticipada
}


def _week_id(index):
    # Identificador entero creciente y único por semana ISO (año*100 + semana),
    # su orden numérico coincide con el orden cronológico.
    iso = index.isocalendar()
    return iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)


def indicators(df, umbral_pos, k_sem, n_vol, hold_bars, umbral_salida):
    wk = _week_id(df.index)  # Series alineada a df.index

    # Rango acumulado de la semana en curso: solo usa las barras ya cerradas
    # desde el lunes hasta la barra actual (cummax/cummin son expanding hacia atrás).
    max_acum = df.groupby(wk)["high"].cummax()
    min_acum = df.groupby(wk)["low"].cummin()
    rango_acum = (max_acum - min_acum).replace(0.0, np.nan)
    posicion_en_rango = (df["close"] - min_acum) / rango_acum

    # Retorno acumulado de la semana hasta la barra actual: usa el primer
    # "open" de la semana, que ya es conocido desde el lunes.
    open_sem = df.groupby(wk)["open"].transform("first")
    ret_sem_acum = (df["close"] - open_sem) / open_sem

    # --- Volatilidad histórica del retorno semanal, SIN lookahead ---
    # Retorno semanal COMPLETO por semana (open del lunes -> close del viernes).
    # Este valor solo se conoce por completo al cerrar la semana.
    weekly_open = df.groupby(wk)["open"].first()
    weekly_close = df.groupby(wk)["close"].last()
    weekly_return = (weekly_close - weekly_open) / weekly_open

    # Std de las n_vol semanas anteriores. El shift(1) es la clave: el valor
    # que queda indexado en la semana W usa exclusivamente semanas ya
    # cerradas antes de W (W-n_vol .. W-1), nunca la semana en curso.
    weekly_vol_prev = weekly_return.rolling(n_vol, min_periods=n_vol).std().shift(1)

    # Se traslada ese valor (ya conocido antes de que empiece la semana W)
    # a todas las barras de la semana W.
    vol_sem_historica = wk.map(weekly_vol_prev)

    out = pd.DataFrame(index=df.index)
    out["max_acum"] = max_acum
    out["min_acum"] = min_acum
    out["posicion_en_rango"] = posicion_en_rango
    out["ret_sem_acum"] = ret_sem_acum
    out["vol_sem_historica"] = vol_sem_historica
    return out


def generate_signals(df, umbral_pos, k_sem, n_vol, hold_bars, umbral_salida):
    ind = indicators(df, umbral_pos, k_sem, n_vol, hold_bars, umbral_salida)

    dow = df.index.dayofweek  # lunes=0 ... jueves=3, viernes=4
    es_jue_vie = pd.Series((dow == 3) | (dow == 4), index=df.index)

    cond_pos = ind["posicion_en_rango"] < umbral_pos
    cond_ret = ind["ret_sem_acum"] < (-k_sem * ind["vol_sem_historica"])

    señal_bruta = (es_jue_vie & cond_pos & cond_ret).fillna(False).to_numpy()
    pos_vals = ind["posicion_en_rango"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            p = pos_vals[i]
            recupera_mediana = (not np.isnan(p)) and (p > umbral_salida)
            if barras_transcurridas >= hold_bars or recupera_mediana:
                exits[i] = True
                en_posicion = False
                barra_entrada = -1
                continue  # no reabrir en la misma barra en la que se cierra

        if (not en_posicion) and señal_bruta[i]:
            entries[i] = True
            en_posicion = True
            barra_entrada = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits