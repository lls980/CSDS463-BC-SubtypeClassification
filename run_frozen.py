import sys, runpy, hashlib, atexit, torch
torch.set_grad_enabled(False)                       # freeze weights and gradients 
_orig_train, _orig_lsd, _models = torch.nn.Module.train, torch.nn.Module.load_state_dict, []
torch.nn.Module.train = lambda self, mode=True: _orig_train(self, False)   # always eval mode
def _hash(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():             # weights AND buffers (BN stats)
        h.update(k.encode()); h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]
def _lsd(self, *a, **k):
    r = _orig_lsd(self, *a, **k)
    self.eval()
    for p in self.parameters(): p.requires_grad_(False)
    _models.append((type(self).__name__, self, _hash(self)))
    print(f'[frozen] {type(self).__name__}: eval, requires_grad=False, hash {_models[-1][2]}', flush=True)
    return r
torch.nn.Module.load_state_dict = _lsd
@atexit.register
def _report():
    for n, m, h0 in _models:
        h1 = _hash(m)
        print(f'[frozen] {n}: start {h0} end {h1} -> {"UNCHANGED" if h0 == h1 else "CHANGED!"}', flush=True)
sys.argv = ['main.py'] + sys.argv[1:]
runpy.run_path('main.py', run_name='__main__')
