import numpy as np
import pandas as pd

PARAM_SPACE = {
    "qr_hi": (0.30, 0.55, "float"),
    "qc_lo": (0.10, 0.40, "float"),
    "hold_sessions": (2, 6, "int"),
}

# ---- Constantes fijas de la tesis (no son ejes de la grilla) ----
_QR_LO = 0.15          # cuantil inferior fijo del tramo nocturno
_PART_MAX = 1.15       # participacion maxima permitida (constante)
_ATR_N = 20            # periodo de ATR
_ATR_STOP_MULT = 3.0   # stop fijo en ATR
_HIST_WIN = 250        # ventana de historia para los cuantiles propios
_HIST_MIN = 60         # minimo de observaciones para que el cuantil sea valido
_PART_WIN = 20         # ventana de apariciones para la mediana de V_on
_PART_MIN = 8


def _night_cash_participation(df):
    """Construye, sin usar datos futuros, las series nocturnas/de contado y
    sus umbrales historicos, definidos unicamente sobre las barras de 12:00."""
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    hour = df.index.hour
    weekday = df.index.weekday  # lunes=0 ... domingo=6

    mask12 = hour == 12
    mask_session = mask12 & np.isin(weekday, [1, 2, 3, 4])  # martes..viernes

    # r_on: close(12:00) / close(20:00 de la sesion anterior) - 1
    # 20:00(D-1) esta 4 barras antes de 12:00(D) en una grilla 00/04/08/12/16/20
    r_on = close / close.shift(4) - 1.0

    # r_cash de la sesion anterior: close(20:00 D-1)/close(12:00 D-1) - 1
    # ambos terminos ya estan disponibles (shift 4 y shift 6) al leer la barra de 12:00
    r_cash = close.shift(4) / close.shift(6) - 1.0

    # V_on: volumen de los cuatro bloques nocturnos (00,04,08,12), todos <= barra actual
    v_on = volume + volume.shift(1) + volume.shift(2) + volume.shift(3)

    # --- umbrales propios, calculados SOLO sobre apariciones pasadas (hour==12) ---
    r_on_hist = r_on.where(mask12)
    r_cash_hist = r_cash.where(mask12)
    v_on_hist = v_on.where(mask12)

    r_on_sub = r_on_hist.dropna()
    r_cash_sub = r_cash_hist.dropna()
    v_on_sub = v_on_hist.dropna()

    qr_lo_roll = r_on_sub.rolling(_HIST_WIN, min_periods=_HIST_MIN).quantile(_QR_LO).shift(1)

    v_on_med_roll = v_on_sub.rolling(_PART_WIN, min_periods=_PART_MIN).median().shift(1)
    participation_sub = v_on_sub / v_on_med_roll

    def _project(sub_series, name):
        out = pd.Series(np.nan, index=df.index, name=name)
        out.loc[sub_series.index] = sub_series.values
        return out

    qr_lo_thr = _project(qr_lo_roll, "qr_lo_thr")
    participation = _project(participation_sub, "participation")

    # ATR(20) causal
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    return {
        "mask_session": mask_session,
        "r_on": r_on,
        "r_cash": r_cash,
        "v_on": v_on,
        "r_on_sub": r_on_sub,
        "r_cash_sub": r_cash_sub,
        "v_on_sub": v_on_sub,
        "qr_lo_thr": qr_lo_thr,
        "participation": participation,
        "atr20": atr20,
        "open": open_,
        "close": close,
        "hour": hour,
    }


def _thresholds(ctx, qr_hi, qc_lo):
    r_on_sub = ctx["r_on_sub"]
    r_cash_sub = ctx["r_cash_sub"]

    qr_hi_roll = r_on_sub.rolling(_HIST_WIN, min_periods=_HIST_MIN).quantile(qr_hi).shift(1)
    qc_lo_roll = r_cash_sub.rolling(_HIST_WIN, min_periods=_HIST_MIN).quantile(qc_lo).shift(1)

    index = ctx["r_on"].index
    qr_hi_thr = pd.Series(np.nan, index=index, name="qr_hi_thr")
    qr_hi_thr.loc[qr_hi_roll.index] = qr_hi_roll.values

    qc_lo_thr = pd.Series(np.nan, index=index, name="qc_lo_thr")
    qc_lo_thr.loc[qc_lo_roll.index] = qc_lo_roll.values

    return qr_hi_thr, qc_lo_thr


def indicators(df, qr_hi, qc_lo, hold_sessions):
    ctx = _night_cash_participation(df)
    qr_hi_thr, qc_lo_thr = _thresholds(ctx, qr_hi, qc_lo)

    entry_signal = (
        ctx["mask_session"]
        & (ctx["r_on"] >= ctx["qr_lo_thr"])
        & (ctx["r_on"] <= qr_hi_thr)
        & (ctx["r_cash"] >= qc_lo_thr)
        & (ctx["participation"] <= _PART_MAX)
    ).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["r_on"] = ctx["r_on"]
    out["r_cash"] = ctx["r_cash"]
    out["v_on"] = ctx["v_on"]
    out["participation"] = ctx["participation"]
    out["qr_lo_thr"] = ctx["qr_lo_thr"]
    out["qr_hi_thr"] = qr_hi_thr
    out["qc_lo_thr"] = qc_lo_thr
    out["atr20"] = ctx["atr20"]
    out["entry_signal_cont"] = entry_signal.astype(float)
    return out


def generate_signals(df, qr_hi, qc_lo, hold_sessions):
    ctx = _night_cash_participation(df)
    qr_hi_thr, qc_lo_thr = _thresholds(ctx, qr_hi, qc_lo)

    entry_signal = (
        ctx["mask_session"]
        & (ctx["r_on"] >= ctx["qr_lo_thr"])
        & (ctx["r_on"] <= qr_hi_thr)
        & (ctx["r_cash"] >= qc_lo_thr)
        & (ctx["participation"] <= _PART_MAX)
    ).fillna(False)

    # La senal se lee al cierre del bloque de 12:00; se ejecuta al open del
    # bloque siguiente (16:00), que es la barra inmediatamente posterior.
    entries = entry_signal.shift(1).fillna(False).astype(bool)

    hold_sessions = int(hold_sessions)
    offset = 6 * hold_sessions + 1  # lleva del 16:00 de entrada al 20:00 de salida
    exits_time = entries.shift(offset, fill_value=False)

    open_ = ctx["open"]
    close = ctx["close"]
    atr20 = ctx["atr20"]
    hour = ctx["hour"]

    entry_price = pd.Series(np.where(entries, open_, np.nan), index=df.index).ffill()
    entry_atr = pd.Series(np.where(entries, atr20, np.nan), index=df.index).ffill()
    stop_price = entry_price - _ATR_STOP_MULT * entry_atr

    # el stop solo se evalua en cierres de 16:00 y 20:00 (nunca en la barra de 00:00)
    stop_mask = np.isin(hour, [16, 20])
    stop_cond = stop_mask & (close <= stop_price)
    stop_cond = pd.Series(stop_cond, index=df.index).fillna(False)

    exits = (exits_time | stop_cond).fillna(False).astype(bool)

    return entries, exits