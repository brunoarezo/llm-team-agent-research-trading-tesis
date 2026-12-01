import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (2, 10, "int"),      # barras (lun-jue) de la ventana reciente de rango
    "last_n": (5, 20, "int"),       # barras (lun-jue) de la ventana base/previa de rango
    "contract_q": (0.3, 0.9, "float"),  # umbral de contracción: recent < contract_q * baseline
    "hold_bars": (1, 8, "int"),     # barras de 4h desde la entrada hasta la salida
}


def _true_range(df):
    # Rango verdadero estándar, solo usa la barra actual y el cierre de la barra anterior.
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def _last_friday_bar_mask(df):
    # Última barra de 4h del viernes. Se determina solo con el timestamp propio
    # de cada barra (día de la semana y hora de apertura), nunca con barras
    # futuras: barras de 4h alineadas a medianoche UTC producen aperturas en
    # 00,04,08,12,16,20; la de las 20h es la última del día. Esto es un dato
    # de calendario conocido de antemano, no información futura de precio.
    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    return (weekday == 4) & (hour == 20)


def _range_contraction(df, range_n, last_n):
    tr = _true_range(df)
    weekday = pd.Series(df.index.weekday, index=df.index)
    mon_thu_mask = weekday <= 3  # lunes a jueves: la semana ya "cerrada" antes del viernes

    # Subserie compacta solo con barras lunes-jueves, en orden cronológico.
    tr_mt = tr[mon_thu_mask]

    # Ventana reciente: últimas range_n barras lun-jue.
    recent_avg = tr_mt.rolling(range_n, min_periods=range_n).mean()
    # Ventana base: las last_n barras lun-jue inmediatamente anteriores a la ventana reciente.
    baseline_avg = tr_mt.shift(range_n).rolling(last_n, min_periods=last_n).mean()

    # Se propagan hacia adelante (solo con información ya conocida) hasta las
    # barras de viernes/fin de semana, para que la barra de entrada del viernes
    # use el último valor calculado con el cierre del jueves.
    recent_avg_full = recent_avg.reindex(df.index).ffill()
    baseline_avg_full = baseline_avg.reindex(df.index).ffill()

    range_ratio = recent_avg_full / baseline_avg_full

    return tr, recent_avg_full, baseline_avg_full, range_ratio


def indicators(df, range_n, last_n, contract_q, hold_bars):
    tr, recent_avg_full, baseline_avg_full, range_ratio = _range_contraction(
        df, range_n, last_n
    )

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["recent_avg_range"] = recent_avg_full
    out["baseline_avg_range"] = baseline_avg_full
    out["range_ratio"] = range_ratio
    out["contract_threshold"] = contract_q
    return out


def generate_signals(df, range_n, last_n, contract_q, hold_bars):
    tr, recent_avg_full, baseline_avg_full, range_ratio = _range_contraction(
        df, range_n, last_n
    )

    is_last_friday_bar = _last_friday_bar_mask(df)

    valid = recent_avg_full.notna() & baseline_avg_full.notna() & (baseline_avg_full > 0)
    contracted = valid & (range_ratio < contract_q)

    entries = (is_last_friday_bar & contracted).fillna(False).astype(bool)

    # Salida hold_bars barras de 4h después de cada entrada (desplazamiento
    # positivo: solo usa información pasada respecto a la barra actual).
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits