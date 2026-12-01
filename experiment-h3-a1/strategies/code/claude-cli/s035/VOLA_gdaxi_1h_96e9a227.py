import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "p_umbral": (0.5, 2.5, "float"),        # multiplo de sn que dispara la entrada
    "lookback_sesiones": (20, 120, "int"),   # ventana (en noches) para sn y para la mediana de volumen
    "vol_quantile": (0.3, 0.7, "float"),     # cuantil de volumen nocturno bajo el cual se considera "libro fino"
    "stop_mult": (1.0, 3.0, "float"),        # multiplo del desplazamiento nocturno usado como stop
}

# Convencion horaria (CET) sobre barras de 1h:
CASH_CLOSE_HOUR = 17   # barra 17:00-18:00 -> contiene el cierre de contado aleman (~17:30 CET)
CASH_OPEN_HOUR = 8     # barra 08:00-09:00 -> primera barra de la sesion europea (posible entrada)
LAST_NIGHT_HOUR = 7    # barra 07:00-08:00 -> ultima barra de la ventana nocturna


def _night_key(idx):
    """Para cada barra devuelve la fecha (Timestamp normalizado) del cierre de
    contado que abrio la noche a la que pertenece esa barra. NaT si la barra
    no es nocturna (sesion de contado en curso)."""
    hour = idx.hour
    norm_date = pd.Series(idx.normalize(), index=idx)
    is_evening = hour > CASH_CLOSE_HOUR   # 18..23h -> misma fecha de calendario que el cierre
    is_early = hour < CASH_OPEN_HOUR      # 0..7h  -> la noche empezo el dia de calendario anterior
    key = pd.Series(pd.NaT, index=idx)
    key[is_evening] = norm_date[is_evening]
    key[is_early] = norm_date[is_early] - pd.Timedelta(days=1)
    return key


def _compute_series(df, lookback_sesiones, vol_quantile):
    hour = df.index.hour
    min_p = max(5, lookback_sesiones // 3)

    # Cierre de contado del dia, propagado hacia adelante (causal: solo mira al pasado)
    close_ref = df["close"].where(hour == CASH_CLOSE_HOUR).ffill()

    # Desplazamiento nocturno n, medido unicamente en la ultima barra de la noche
    n_raw = np.log(df["close"] / close_ref)
    n_last_night = n_raw.where(hour == LAST_NIGHT_HOUR)

    # Serie "por sesion" (una observacion por noche) para los estadisticos rodantes.
    # shift(1) excluye la noche en curso: sn se calcula solo con noches ya cerradas.
    n_daily = n_last_night.dropna()
    sn_daily = n_daily.rolling(lookback_sesiones, min_periods=min_p).std().shift(1)

    # Volumen acumulado dentro de cada ventana nocturna (causal: cumsum dentro del grupo-noche)
    night_key = _night_key(df.index)
    vol_cum = df.groupby(night_key)["volume"].cumsum()
    night_vol_total = vol_cum.where(hour == LAST_NIGHT_HOUR)
    night_vol_daily = night_vol_total.dropna()
    vol_thresh_daily = night_vol_daily.rolling(lookback_sesiones, min_periods=min_p).quantile(vol_quantile).shift(1)

    # Se propagan (ffill) los valores "de sesion" hasta la barra de entrada (08:00) y siguientes.
    n_night_ff = n_last_night.ffill()
    sn_ff = sn_daily.reindex(df.index).ffill()
    night_vol_ff = night_vol_total.ffill()
    vol_thresh_ff = vol_thresh_daily.reindex(df.index).ffill()

    return {
        "hour": hour,
        "close_ref": close_ref,
        "n_night": n_night_ff,
        "sn": sn_ff,
        "night_vol": night_vol_ff,
        "vol_thresh": vol_thresh_ff,
    }


def _entry_mask(df, p_umbral, lookback_sesiones, vol_quantile):
    s = _compute_series(df, lookback_sesiones, vol_quantile)
    hour = s["hour"]
    is_open_bar = (hour == CASH_OPEN_HOUR)
    hueco_bajista = s["n_night"] < (-p_umbral * s["sn"])
    libro_fino = s["night_vol"] < s["vol_thresh"]
    entries = (is_open_bar & hueco_bajista & libro_fino).fillna(False)
    return entries, s


def indicators(df, p_umbral, lookback_sesiones, vol_quantile, stop_mult):
    entries, s = _entry_mask(df, p_umbral, lookback_sesiones, vol_quantile)

    n_over_sn = (s["n_night"] / s["sn"]).replace([np.inf, -np.inf], np.nan)

    entry_price = df["close"].where(entries).ffill()
    n_abs_at_entry = s["n_night"].abs().where(entries).ffill()
    stop_level = entry_price * np.exp(-stop_mult * n_abs_at_entry)

    out = pd.DataFrame(index=df.index)
    out["close_ref"] = s["close_ref"]
    out["n_night"] = s["n_night"]
    out["sn"] = s["sn"]
    out["n_over_sn"] = n_over_sn
    out["night_vol"] = s["night_vol"]
    out["vol_thresh"] = s["vol_thresh"]
    out["stop_level"] = stop_level
    return out


def generate_signals(df, p_umbral, lookback_sesiones, vol_quantile, stop_mult):
    entries, s = _entry_mask(df, p_umbral, lookback_sesiones, vol_quantile)
    hour = s["hour"]
    close_ref = s["close_ref"]

    entry_price = df["close"].where(entries).ffill()
    n_abs_at_entry = s["n_night"].abs().where(entries).ffill()
    stop_level = entry_price * np.exp(-stop_mult * n_abs_at_entry)

    recupero_cierre = df["close"] >= close_ref
    cierre_sesion_eu = (hour == CASH_CLOSE_HOUR)
    stop_hit = df["low"] <= stop_level

    exits = (recupero_cierre | cierre_sesion_eu | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits