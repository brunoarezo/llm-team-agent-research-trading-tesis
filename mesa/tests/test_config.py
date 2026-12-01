"""Los topes de la mesa escalan con el presupuesto (decisions/0158)."""
import pytest

from mesa import config as C


@pytest.mark.parametrize("p, lotes, hipotesis, subagentes, turnos, minutos", [
    (23, 6, 46, 100, 224, 316),   # 5 h 16
    (6, 2, 12, 32, 88, 112),      # 1 h 52
    (1, 1, 2, 12, 48, 52),
])
def test_topes_por_presupuesto(p, lotes, hipotesis, subagentes, turnos, minutos):
    assert C.max_lotes(p) == lotes
    assert C.max_hipotesis_evaluadas(p) == hipotesis
    assert C.max_subagentes(p) == subagentes
    assert C.max_turnos(p) == turnos
    assert C.timeout_s(p) == minutos * 60


def test_los_lotes_alcanzan_para_las_hipotesis():
    for p in range(1, 40):
        assert C.max_lotes(p) * C.LOTE_MAX >= C.max_hipotesis_evaluadas(p)


def test_ya_no_hay_constantes_fijas():
    assert not hasattr(C, "MAX_TURNOS") and not hasattr(C, "TIMEOUT_S")
    assert C.MAX_FICHAS_POR_ENCARGO == 4
