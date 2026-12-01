import pandas as pd
import numpy as np

# Numero fijo de barras de 1h en la sesion regular de EE. UU. para TSLA.
# Es un hecho estructural del calendario de mercado (no se deriva de precios
# futuros de ninguna fecha concreta): se usa solo para fijar, de forma
# causal, la posicion de la ultima barra de la jornada dentro de cada dia.
BARS_PER_DAY = 8

PARAM_SPACE = {
    "kmax": (0.7, 1.4, "float"),
    "qtop": (0.55, 0.97, "float"),
    "n_atr": (15, 160, "int"),
    "hold": (1, 3, "int"),
}


def _bar_position(df):
    # Posicion de la barra DENTRO de su fecha, contada desde la primera
    # barra disponible del dia. cumcount() es estrictamente causal: la
    # posicion de la barra i solo depende de cuantas barras de la misma
    # fecha ya ocurrieron hasta e incluyendo i, nunca de barras futuras.
    dates = pd.Series(df.index.date, index=df.index)
    bar_num = dates.groupby(dates).cumcount() + 1
    return dates, bar_num


def indicators(df, kmax, qtop, n_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    _, bar_num = _bar_position(df)

    rng = high - low
    tr = rng
    # ATR_i = media de TR sobre las n_atr barras ANTERIORES a i, sin incluir
    # i: se desplaza la serie un paso antes de promediar.
    atr = tr.shift(1).rolling(window=int(n_atr), min_periods=int(n_atr)).mean()

    pos = (close - low) / rng
    pos = pos.where(rng > 0, other=np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["tr_atr_ratio"] = tr / atr
    out["pos"] = pos
    out["bar_num"] = bar_num.astype(float)
    out["kmax_threshold"] = kmax * atr
    out["qtop_level"] = float(qtop)
    out["hold_bars"] = float(hold)
    return out


def generate_signals(df, kmax, qtop, n_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    dates, bar_num = _bar_position(df)

    rng = high - low
    tr = rng
    atr = tr.shift(1).rolling(window=int(n_atr), min_periods=int(n_atr)).mean()

    pos = (close - low) / rng
    pos = pos.where(rng > 0, other=np.nan)
    valid_bar = rng > 0

    # Señal en la barra i, usando solo datos de i y anteriores (ATR excluye
    # la barra i). No se decide aqui si i es la ultima barra de su fecha:
    # eso se resuelve mas abajo comparando contra la barra ANTERIOR, nunca
    # mirando hacia adelante.
    signal_raw = (tr >= kmax * atr) & (pos >= qtop) & valid_bar & atr.notna()
    signal_raw = signal_raw.fillna(False)

    # hour_ok marca que la barra no es la de las 00:00 del broker.
    hour_ok = pd.Series(df.index.hour != 0, index=df.index)

    # same_date_as_prev, en la fila t, compara la fecha de t (actual) con la
    # fecha de t-1 (pasado, via shift(1)). Es causal: solo usa el presente y
    # el pasado. Si la fila t es la primera barra de un dia nuevo, esto es
    # False, y por lo tanto la señal generada en la ultima barra del dia
    # anterior queda descartada automaticamente, sin necesidad de marcar
    # "es la ultima barra" mirando hacia el futuro.
    same_date_as_prev = dates.eq(dates.shift(1)).fillna(False)
    hour_ok_prev = hour_ok.shift(1).fillna(False)

    # Entrada al OPEN de la barra i+1: senal en i (shift(1), pasado) Y la
    # barra actual (i+1) pertenece a la misma fecha que i. Todo causal.
    entries = signal_raw.shift(1).fillna(False) & same_date_as_prev & hour_ok & hour_ok_prev

    # Salida por tenencia: hold barras despues de la entrada. entries.shift(hold)
    # con hold positivo desplaza la señal de entrada HACIA ADELANTE en el
    # tiempo (de una fila pasada a la fila actual), lo que es causal: en la
    # fila t solo se usa el valor que 'entries' tuvo hold filas antes.
    hold_exit = entries.shift(int(hold)).fillna(False)

    # Salida forzada por cierre de jornada: la posicion de la barra DENTRO
    # de su fecha (causal, cumcount) alcanza el tope fijo de la sesion
    # regular. No depende de ninguna barra futura: BARS_PER_DAY es una
    # constante de calendario, no un valor calculado a partir de precios
    # que todavia no ocurrieron.
    day_cap_exit = bar_num.eq(BARS_PER_DAY)

    exits = (hold_exit | day_cap_exit) & hour_ok

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits