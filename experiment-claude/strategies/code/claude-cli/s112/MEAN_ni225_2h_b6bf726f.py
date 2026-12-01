import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversion del cierre de Wall Street en el Nikkei
# ---------------------------------------------------------------------------
# Tesis: el CFD del ni225 se reprecifica mecanicamente durante la "noche"
# japonesa (cuando el flujo domestico real esta ausente) siguiendo la
# correlacion con el sp500. Esa reprecificacion nocturna sobrerreacciona
# porque no hay contraparte real que la discipline, y se corrige quaparcialmente
# cuando reaparece liquidez autentica. Se mide con un z-score del retorno
# acumulado de las ultimas `night_n` barras de 2h, normalizado por la
# volatilidad reciente de esas barras. Solo se compra si, ademas de una caida
# anormal, el precio sigue por encima de una media de largo plazo (para no
# comprar dentro de un derrumbe estructural real). La salida es por tiempo
# maximo de tenencia o por objetivo de beneficio en unidades de la misma
# volatilidad usada en la entrada.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "night_n": (2, 8, "int"),      # barras de 2h que componen la ventana "nocturna" a evaluar
    "vol_n": (10, 60, "int"),      # ventana para estimar la volatilidad de retornos de 2h
    "drop_z": (0.5, 3.0, "float"), # umbral (en desvios) de caida anormal para disparar la entrada
    "hold_max": (1, 8, "int"),     # barras maximas de tenencia tras la entrada
    "tp_z": (0.5, 3.0, "float"),   # objetivo de beneficio, en desvios de la volatilidad de entrada
}


def indicators(df, night_n, vol_n, drop_z, hold_max, tp_z):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad de retornos de 2h, solo con datos pasados/actuales.
    vol = log_ret.rolling(vol_n, min_periods=vol_n).std()

    # Retorno acumulado de las ultimas night_n barras cerradas (la "ventana nocturna").
    night_cum_ret = log_ret.rolling(night_n, min_periods=night_n).sum()

    denom = vol * np.sqrt(float(night_n))
    denom = denom.where(denom > 0)
    rz = night_cum_ret / denom

    # Filtro de tendencia de largo plazo (evita comprar dentro de un derrumbe
    # estructural): ventana mas larga que la de volatilidad, derivada de vol_n
    # para no gastar un parametro libre adicional.
    trend_window = int(vol_n) * 3
    trend_sma = close.rolling(trend_window, min_periods=trend_window).mean()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "vol_2h": vol,
            "night_cum_ret": night_cum_ret,
            "rz": rz,
            "trend_sma": trend_sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, night_n, vol_n, drop_z, hold_max, tp_z):
    ind = indicators(df, night_n, vol_n, drop_z, hold_max, tp_z)

    close = df["close"].to_numpy()
    rz = ind["rz"].to_numpy()
    vol = ind["vol_2h"].to_numpy()
    trend_sma = ind["trend_sma"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = ~np.isnan(rz) & ~np.isnan(trend_sma)
    # Caida nocturna anormal (rz muy negativo) pero con el precio todavia por
    # encima de la tendencia de largo plazo: reprecificacion por falta de
    # liquidez, no una tendencia bajista real en curso.
    candidate = valid & (rz < -drop_z) & (close > trend_sma)

    in_position = False
    bars_held = 0
    entry_price = np.nan
    entry_vol = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1

            ret_since_entry = 0.0
            if entry_price > 0 and not np.isnan(close[i]):
                ret_since_entry = np.log(close[i] / entry_price)

            tp_hit = (
                not np.isnan(entry_vol)
                and entry_vol > 0
                and ret_since_entry >= tp_z * entry_vol
            )
            time_hit = bars_held >= hold_max

            if tp_hit or time_hit:
                exits[i] = True
                in_position = False
                bars_held = 0
                entry_price = np.nan
                entry_vol = np.nan
        else:
            if candidate[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                entry_price = close[i]
                entry_vol = vol[i] if not np.isnan(vol[i]) else 0.0

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s