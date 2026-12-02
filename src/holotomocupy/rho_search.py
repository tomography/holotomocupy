"""Coordinate search on the CG preconditioner rho, shared by Rec and RecNFP."""
import numpy as np
import pandas as pd

from .logger_config import logger


def estimate_rho(rec, vars, grads, etas, keys, score, columns,
                 niter_trial=16, max_extend=8):
    """Search rho[k] for every k in keys[1:] that is non-zero; keys[0] is the
    reference scale and stays.  Per key: try init, 2*init, init/2, keep going
    by x2 or /2 while it improves (at most max_extend), keep the winner.
    Each trial restarts from a snapshot and runs niter_trial iterations scored
    by score(); a blow-up scores inf.  Updates rec.rho_sq and rec.rho, and
    returns {key: [(rho, err), ...]}."""
    snap = {k: v.copy() for k, v in vars.items()}
    saved = (rec.table.copy(), rec.start_iter, rec.niter, rec.error_step,
             rec.checkpoint_step)
    rec.niter, rec.checkpoint_step = niter_trial, -1
    rec.error_step = int(getattr(rec, 'rho_trial_error_step', -1))  # -1: silent trials

    def reset():
        for k, v in vars.items():
            v[:] = snap[k]
        for d in (grads, etas):
            for buf in d.values():
                buf[:] = 0
        rec.table = pd.DataFrame(columns=columns)
        rec.start_iter = 0

    def log(msg):
        if rec.rank == 0:
            logger.warning(msg)

    cache = {}  # by full rho vector: one key's winner is the next key's centre

    def trial(rho):
        if rho not in cache:
            reset()
            rec.rho_sq = {k: r**2 for k, r in zip(keys, rho)}
            try:
                rec.iterate(vars, grads, etas, writer=None)
                err = float(score())
                cache[rho] = err if np.isfinite(err) else float('inf')
            except Exception as e:
                log(f'rho trial {rho} crashed ({type(e).__name__}: {e}) -> err=inf')
                cache[rho] = float('inf')
        return cache[rho]

    base = [float(np.sqrt(rec.rho_sq[k])) for k in keys]
    log(f'estimate_rho_coord: start from {base}, niter_trial={niter_trial}')
    history = {}
    for i, name in enumerate(keys[1:], start=1):
        init = base[i]
        if init <= 0:
            history[name] = []  # frozen
            continue
        seen = {}

        def probe(v):
            rho = tuple(base[:i] + [v] + base[i + 1:])
            cached = rho in cache
            seen[v] = trial(rho)
            log(f'  {name}={v:g}  err={seen[v]:.4e}{" (cached)" if cached else ""}')
            return seen[v]

        e_c, e_up, e_dn = probe(init), probe(2 * init), probe(init / 2)
        best = init
        if not (e_c <= e_up and e_c <= e_dn):
            f = 2.0 if e_up < e_dn else 0.5
            best, e_best = init * f, min(e_up, e_dn)
            for _ in range(max_extend):
                e = probe(best * f)
                if e >= e_best:
                    break
                best, e_best = best * f, e
        log(f'  -> best {name}={best:g}')
        base[i] = best
        history[name] = sorted(seen.items())

    reset()
    rec.table, rec.start_iter, rec.niter, rec.error_step, rec.checkpoint_step = saved
    rec.rho_sq = {k: r**2 for k, r in zip(keys, base)}
    rec.rho = list(base)
    log(f'estimate_rho_coord: final rho = {base}')
    return history
