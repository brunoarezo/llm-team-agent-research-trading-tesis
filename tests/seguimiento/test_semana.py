"""Hasta qué instante se publica una serie, por instrumento."""
import pandas as pd

from team_agent.seguimiento.semana import corte_publicable, fin_de_semana_iso, inicio_de_semana_iso


def _indice_fx(semanas: int) -> pd.DatetimeIndex:
    """Barras de 5 minutos de lunes 00:00 a viernes 23:55, N semanas."""
    partes = []
    lunes = pd.Timestamp("2026-01-05")          # lunes ISO
    for s in range(semanas):
        ini = lunes + pd.Timedelta(weeks=s)
        fin = ini + pd.Timedelta(days=4, hours=23, minutes=55)
        partes.append(pd.date_range(ini, fin, freq="5min"))
    idx = partes[0]
    for p in partes[1:]:
        idx = idx.union(p)
    return idx


def test_inicio_y_fin_de_semana_iso():
    mie = pd.Timestamp("2026-04-29 13:00")       # miércoles
    assert inicio_de_semana_iso(mie) == pd.Timestamp("2026-04-27")
    assert fin_de_semana_iso(mie) == pd.Timestamp("2026-05-04")   # lunes siguiente, exclusivo


def test_a_mitad_de_semana_se_publica_hasta_la_medianoche_anterior():
    idx = pd.date_range("2026-09-28", "2026-10-02 02:15", freq="5min")   # viernes de madrugada
    assert corte_publicable(idx) == pd.Timestamp("2026-10-02")           # el jueves entero entra


def test_el_viernes_sin_su_ultima_barra_no_se_publica():
    # decisions/0140: el anexado descarta la última barra descargada. Corriendo en fin de semana, el
    # parquet termina el viernes 23:50 y la hora de las 23:00 está incompleta; la tolerancia de una
    # hora del corte semanal la daba por completa y publicaba un punto que después cambiaba.
    idx = _indice_fx(2)
    idx = idx[idx < idx[-1]]
    assert corte_publicable(idx) == idx[-1].normalize()


def test_con_datos_del_lunes_el_viernes_entra_entero():
    viejo = _indice_fx(2)
    lunes = fin_de_semana_iso(viejo[-1])
    idx = viejo.union(pd.date_range(lunes, lunes + pd.Timedelta(hours=3), freq="5min"))
    assert corte_publicable(idx) == lunes


def test_el_corte_cierra_todas_las_barras_de_15min_a_4h():
    idx = pd.date_range("2026-09-28", "2026-10-01 17:35", freq="5min")
    corte = corte_publicable(idx)
    for paso in ("15min", "30min", "1h", "2h", "4h"):
        assert corte == corte.floor(paso)
