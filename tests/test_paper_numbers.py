"""CPU tests of the paper pipeline (no model, no data): the committed scores rebuild results/paper_numbers.json exactly,
paper/numbers.tex and results/number_inventory.csv are up to date with it, every \\pn key used in the report is defined,
and the paper-run implementation (tokalign/aligner.py)
computes the same TokAlign map and block-site map as the library (tokalign/stages.py)."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tokalign.aligner import Aligner  # noqa: E402
from tokalign.stages import Stack, StageConfig, fold  # noqa: E402


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scores_rebuild_paper_numbers_exactly():
    agg = _module('make_paper_numbers', ROOT / 'scripts' / 'make_paper_numbers.py')
    committed = json.loads((ROOT / 'results' / 'paper_numbers.json').read_text())
    assert agg.compare(committed, agg.build()) == []


def test_numbers_tex_is_current_and_covers_the_report():
    mk = _module('make_numbers', ROOT / 'paper' / 'make_numbers.py')
    numbers = mk.build()
    assert (ROOT / 'paper' / 'numbers.tex').read_text() == mk.render(numbers)
    for tex in (ROOT / 'paper' / 'report' / 'report.tex',):
        used = set(re.findall(r'\\pn\{([^}]*)\}', tex.read_text()))
        assert used and used <= set(numbers), sorted(used - set(numbers))


def test_number_inventory_is_current():
    inv = _module('number_inventory', ROOT / 'scripts' / 'analysis' / 'number_inventory.py')
    assert (ROOT / 'results' / 'number_inventory.csv').read_text() == inv.render(inv.build())


class _Model:
    embed_dim = 8


def _src(seed=0):
    rng = np.random.default_rng(seed)
    L = torch.tensor(rng.normal(size=(768, 768)) * 0.03)
    return {'tok_mu': torch.zeros(768, dtype=torch.float64), 'tok_cov': L @ L.T + 0.05 * torch.eye(768, dtype=torch.float64),
            'head_cov': torch.eye(8, dtype=torch.float64)}


def test_aligner_tokalign_equals_library_stage():
    src = _src()
    rng = np.random.default_rng(1)
    al = Aligner(_Model(), src, dict(tok=True, head='none'), 'cpu')
    st = Stack(src, {'tok'}, StageConfig(), 8, 'cpu')
    for b in range(3):
        p = rng.multivariate_normal(np.zeros(768), src['tok_cov'].numpy(), size=4 * 196) * (1.5 + b)
        x = fold(torch.tensor(p, dtype=torch.float32), 4, (224, 224))
        assert torch.allclose(al.tokenizer(x), st.tokenizer(x), atol=1e-4)


class _Blocks(torch.nn.Module):
    def __init__(self, d=6):
        super().__init__()
        self.embed_dim = d
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(d, d) for _ in range(2)])
        self.norm = torch.nn.Identity()

    def forward(self, t):
        for b in self.blocks:
            t = b(t)
        return self.norm(t)


def test_aligner_place_equals_library_layer_align():
    """The paper-run block-site alignment (Aligner ``place``) and the library LayerAlign give the same tokens, batch by batch."""
    from tokalign.stages import LayerAlign
    rng = np.random.default_rng(5)
    A = torch.tensor(rng.normal(size=(6, 6)))
    cov = A @ A.T + 0.1 * torch.eye(6, dtype=torch.float64)
    src = {**_src(), 'patch_mu': [torch.zeros(6, dtype=torch.float64), torch.tensor(rng.normal(size=6))], 'patch_cov': [cov, 2 * cov],
           'head_cov': torch.eye(6, dtype=torch.float64)}
    torch.manual_seed(1)
    m1 = _Blocks().double(); m2 = _Blocks().double(); m2.load_state_dict(m1.state_dict())
    al = Aligner(m1, src, dict(tok=False, head='none', place=(1,)), 'cpu')
    la = LayerAlign(m2, 2, src, StageConfig(), 'cpu')
    for b in range(3):
        t = torch.randn(3, 1 + 5, 6, dtype=torch.float64) * (1 + b)
        with torch.no_grad():
            assert torch.allclose(m1(t), m2(t), atol=1e-9)
    t = torch.randn(3, 1 + 5, 6, dtype=torch.float64, requires_grad=True)
    m1(t).sum().backward()                                 # a gradient host's backward passes through the map
    assert torch.isfinite(t.grad).all() and al.run_place[1].s2.grad_fn is None
    al.remove(); la.remove()


def test_timing_run_times_the_accuracy_runs():
    """The time columns of Table 1 and of the comparison with other methods: every arm timed through the step its accuracy runs call. On
    the six timing cells of heldout4 the forward-only arms reproduce the test runs' predictions, so their six-cell top-1 equals that of the
    test runs (ETA, which backpropagates, within 0.05 points)."""
    P = json.loads((ROOT / 'results' / 'paper_numbers.json').read_text())
    T = P['rule']['timing']
    assert set(T) == {'neo', 'tok', 'tok+place_b6', 'rule_t6_b4b11', 'rule_t6_b4', 'rule_t6_b11', 'rule_t6_b4b11_random', 'eta+neo', 'sar+neo'}
    assert T['neo']['x_neo'] == 1.0
    cells = ('gaussian_noise-5', 'defocus_blur-3', 'snow-5', 'contrast-5', 'pixelate-3', 'jpeg_compression-5')
    h4 = P['two_site']['held4_vitb']
    two, rl = h4['per_cell_episodic'], P['rule']['held4']['inc']['per_cell']
    for arm, pc in (('neo', two['neo']), ('tok', two['tok']), ('tok+place_b6', two['tok+place_b6']), ('rule_t6_b4b11', rl['rule_t6_b4b11'])):
        assert abs(T[arm]['acc_6cells'] - np.mean([pc[c] for c in cells])) < 1e-9, arm
    assert abs(T['eta+neo']['acc_6cells'] - np.mean([h4['per_cell_eta']['eta+neo'][c] for c in cells])) < 0.05
