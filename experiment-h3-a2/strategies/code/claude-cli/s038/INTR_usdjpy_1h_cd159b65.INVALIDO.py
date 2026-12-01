import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Estrategia: Prima de sesion asiatica en yen - reversion de la deriva nocturna
#
# Todas las series "de sesion" (retorno asiatico, su desviacion tipica,
# rango asiatico, ATR diario) se calculan como series diarias y luego se
# proyectan sobre el indice horario mediante reindex(..., method="ffill").
# ffill SOLO copia hacia adelante un valor ya conocido en el pasado: nunca
# puede traer un valor que dependa de barras futuras. Ademas:
#   - std_asian_return se calcula con rolling(n).std() y se desplaza con
#     shift(1) ANTES de timestampearla, de forma que el valor "conocido" a
#     las 06:00 GMT del dia D solo usa sesiones estrictamente anteriores a D
#     (nunca la propia sesion D).
#   - atr_diario se calcula sobre barras diarias y se desplaza shift(1) para
#     excluir el dia en curso (que a las 07:00 GMT aun esta incompleto).
#   - el rango asiatico usa un rolling(9).max()/min() hacia atras evaluado
#     unicamente en la barra de las 06:00, es decir, ventana estrictamente
#     pasada respecto a esa barra.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),            # umbral en desv. tipicas para considerar el retorno asiatico "anormal"
    "n_sesiones": (5, 30, "int"),        # nº de sesiones pasadas usadas para la desv. tipica del retorno asiatico
    "atr_periodo": (5, 30, "int"),       # periodo del ATR diario usado como filtro de choque
    "atr_mult": (1.0, 3.0, "float"),     # multiplo del ATR diario que no debe superar el rango asiatico
}


def _session_series(df, n_sesiones, atr_periodo):
    """Construye, sin usar informacion futura, las series diarias necesarias
    y las proyecta sobre el indice horario original mediante ffill."""

    idx = df.index
    hours = idx.hour
    close = df["close"]

    # --- Cierre de la sesion asiatica: barra de las 06:00 GMT -------------
    asian_close_06 = close.where(hours == 6).dropna()
    asian_close_by_date = asian_close_06.copy()
    asian_close_by_date.index = asian_close_by_date.index.normalize()

    # --- Cierre ancla: barra de las 22:00 GMT del dia previo --------------
    close_22 = close.where(hours == 22).dropna()
    close_22_by_date = close_22.copy()
    close_22_by_date.index = close_22_by_date.index.normalize()
    # el 22:00 del dia (D-1) precede a la sesion asiatica que cierra a las 06:00 del dia D
    close_22_next_day = close_22_by_date.copy()
    close_22_next_day.index = close_22_next_day.index + pd.Timedelta(days=1)

    common = asian_close_by_date.index.intersection(close_22_next_day.index).sort_values()

    asian_close_al = asian_close_by_date.loc[common]
    prev_anchor_al = close_22_next_day.loc[common]

    # retorno de la sesion asiatica, uno por dia de sesion (dato ya cerrado a las 06:00 GMT)
    asian_return_daily = (asian_close_al / prev_anchor_al) - 1.0

    # el instante en que este dato pasa a ser "conocido" es la propia barra de las 06:00
    known_ts = common + pd.Timedelta(hours=6)

    # --- desv. tipica del retorno asiatico sobre las N sesiones PREVIAS ---
    # rolling().std() en la posicion i usa datos [i-n+1 .. i]; shift(1) mueve
    # ese resultado a la posicion i+1, de modo que el valor asignado al dia D
    # solo depende de sesiones estrictamente anteriores a D.
    std_roll = asian_return_daily.rolling(n_sesiones, min_periods=n_sesiones).std()
    std_excl_current = std_roll.shift(1)

    asian_return_known = pd.Series(asian_return_daily.values, index=known_ts)
    std_known = pd.Series(std_excl_current.values, index=known_ts)
    prev_anchor_known = pd.Series(prev_anchor_al.values, index=known_ts)

    # --- rango de la sesion asiatica: ventana de 9 barras (22:00..06:00) --
    # rolling hacia atras evaluado unicamente en la barra de las 06:00: no
    # usa ninguna barra posterior a esa.
    window = 9
    roll_high = df["high"].rolling(window, min_periods=window).max()
    roll_low = df["low"].rolling(window, min_periods=window).min()
    asian_range_full = (roll_high - roll_low).where(hours == 6).dropna()
    asian_range_known = asian_range_full.reindex(known_ts)

    # --- ATR diario, excluyendo el dia en curso (aun incompleto) ----------
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna(how="all")
    prev_close_d = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close_d).abs(),
            (daily["low"] - prev_close_d).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()
    # shift(1): el ATR "disponible" en el dia D usa solo datos hasta el cierre de D-1
    atr_daily_lagged = atr_daily.shift(1)

    # --- proyeccion sobre el indice horario original (solo hacia adelante) -
    asian_return_col = asian_return_known.reindex(idx, method="ffill")
    std_col = std_known.reindex(idx, method="ffill")
    range_col = asian_range_known.reindex(idx, method="ffill")
    prev_anchor_col = prev_anchor_known.reindex(idx, method="ffill")
    atr_col = atr_daily_lagged.reindex(idx, method="ffill")

    return asian_return_col, std_col, range_col, prev_anchor_col, atr_col


def indicators(df, k, n_sesiones, atr_periodo, atr_mult):
    asian_return_col, std_col, range_col, prev_anchor_col, atr_col = _session_series(
        df, n_sesiones, atr_periodo
    )

    out = pd.DataFrame(index=df.index)
    out["asian_return"] = asian_return_col
    out["std_asian_return"] = std_col
    out["asian_range"] = range_col
    out["atr_diario"] = atr_col
    out["prev_anchor_close"] = prev_anchor_col
    out["umbral_entrada"] = -k * std_col
    out["limite_rango"] = atr_mult * atr_col
    return out


def generate_signals(df, k, n_sesiones, atr_periodo, atr_mult):
    asian_return_col, std_col, range_col, prev_anchor_col, atr_col = _session_series(
        df, n_sesiones, atr_periodo
    )

    hours = df.index.hour

    valid = std_col.notna() & atr_col.notna() & asian_return_col.notna() & range_col.notna()

    entries = (
        (hours == 7)
        & valid
        & (asian_return_col < (-k * std_col))
        & (range_col <= (atr_mult * atr_col))
    )

    in_window = (hours > 7) & (hours <= 16)
    recovery_exit = in_window & prev_anchor_col.notna() & (df["close"] >= prev_anchor_col)
    time_exit = hours == 16

    exits = recovery_exit | time_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits