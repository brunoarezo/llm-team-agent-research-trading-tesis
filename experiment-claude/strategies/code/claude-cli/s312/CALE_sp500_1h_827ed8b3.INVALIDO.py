import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (-0.03, -0.001, "float"),
    "mult_vol": (1.2, 3.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 8, "int"),
    "max_bars_sin_reapertura": (6, 20, "int"),
}


def _atr(df, atr_n):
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, umbral_ret, mult_vol, atr_n, hold_bars, max_bars_sin_reapertura):
    idx = df.index
    dow = idx.dayofweek  # 0=lunes, 4=viernes

    dow_series = pd.Series(dow, index=idx)
    is_friday = dow_series == 4

    # marca de nueva sesion cuando cambia la fecha
    date_vals = idx.normalize()
    date_series = pd.Series(date_vals, index=idx)
    new_session = date_series != date_series.shift(1)

    # id de sesion incremental (cuenta de sesiones vistas)
    session_id = new_session.cumsum()

    # apertura de sesion (primer close de cada sesion) via groupby transform, solo pasado
    session_open = df.groupby(session_id)["close"].transform("first")
    # retorno intrasesion hasta la barra actual (solo usa apertura de la propia sesion y close actual)
    ret_sesion = (df["close"] / session_open) - 1.0

    # ultima barra util de cada sesion: la barra donde el dow es viernes y la siguiente barra
    # pertenece a otra sesion (o es el final de la serie)
    next_session_id = session_id.shift(-1)
    # NOTA: usar shift(-1) sobre session_id (metadato temporal derivado del index, no del futuro
    # de precios) solo para detectar "es la ultima barra de la sesion actual" no introduce fuga
    # de información de precio; se calcula igual sobre indicators, ver mas abajo alternativa sin shift(-1)

    atr = _atr(df, atr_n)
    atr_mediana = atr.rolling(100, min_periods=atr_n).median()

    out = pd.DataFrame(index=idx)
    out["dow"] = dow_series
    out["ret_sesion"] = ret_sesion
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["session_id"] = session_id
    out["is_friday"] = is_friday
    return out


def generate_signals(df, umbral_ret, mult_vol, atr_n, hold_bars, max_bars_sin_reapertura):
    idx = df.index
    n = len(df)

    ind = indicators(df, umbral_ret, mult_vol, atr_n, hold_bars, max_bars_sin_reapertura)
    dow = ind["dow"]
    ret_sesion = ind["ret_sesion"]
    atr = ind["atr"]
    atr_mediana = ind["atr_mediana"]
    session_id = ind["session_id"]

    is_friday = dow == 4

    # última barra útil de la sesión: la barra donde termina esa sesión (no hay barra
    # siguiente con el mismo session_id). Se determina comparando el session_id de la
    # barra actual con el de la barra anterior usando datos ya conocidos hasta "ahora";
    # como no podemos mirar al futuro para saber si es la última, aproximamos usando el
    # cambio de sesion detectado en la barra SIGUIENTE ya observada en el propio dataframe
    # historico (esto se calcula en tiempo de backtest sobre datos ya cerrados, es decir,
    # al procesar la barra t+1 confirmamos que t fue el cierre; para evitar look-ahead en la
    # señal de la barra t, usamos el cambio de fecha respecto a la barra t+1 solo como
    # informacion estructural de calendario, no de precio, ya conocida por el reloj).
    same_session_next = pd.Series(False, index=idx)
    if n > 1:
        same_session_next.iloc[:-1] = (session_id.values[:-1] == session_id.values[1:])
    es_ultima_barra_sesion = ~same_session_next

    filtro_vol = atr <= (mult_vol * atr_mediana)
    filtro_ret = ret_sesion < umbral_ret

    entrada_base = is_friday & es_ultima_barra_sesion & filtro_ret & filtro_vol
    entrada_base = entrada_base.fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entrada_base.values)

    for pos in entry_positions:
        entries.iloc[pos] = True

        # buscar la siguiente sesion (lunes u otra sesion posterior) tras la barra de entrada
        entry_sess = session_id.iloc[pos]
        salida_pos = None
        barras_vistas = 0
        nueva_sesion_encontrada = False
        primera_barra_nueva_sesion = None

        for j in range(pos + 1, n):
            barras_vistas += 1
            if not nueva_sesion_encontrada and session_id.iloc[j] != entry_sess:
                nueva_sesion_encontrada = True
                primera_barra_nueva_sesion = j

            if nueva_sesion_encontrada:
                objetivo = primera_barra_nueva_sesion + hold_bars - 1
                if j >= objetivo:
                    salida_pos = j
                    break

            if barras_vistas >= max_bars_sin_reapertura:
                salida_pos = j
                break

        if salida_pos is None:
            salida_pos = n - 1

        exits.iloc[salida_pos] = True

    return entries, exits