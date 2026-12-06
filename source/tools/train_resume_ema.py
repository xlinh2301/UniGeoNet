"""tools/train.py with an EMA-safe --resume (new file; shared trainer untouched).

Trainer.resume() restores model/optimizer/epoch but leaves ``ema_state`` at the weights the Trainer was
constructed with (init/warm-start weights).  With ema_decay 0.9999 and opt_steps already large, the EMA
used for validation/best.pt would then stay dominated by those stale weights for thousands of steps.
Here the EMA is re-seeded from the resumed (raw last.pt) weights instead.  Same CLI as tools/train.py.
"""

from __future__ import annotations

from engine import trainer as _trainer_mod
from tools import train as _train

_orig_resume = _trainer_mod.Trainer.resume


def _resume_reseed_ema(self, last_path):  # type: ignore[no-untyped-def]
    done = _orig_resume(self, last_path)
    if self.ema_state is not None:
        self.ema_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        print(f"[train_resume_ema] EMA re-seeded from resumed weights (epoch {done})", flush=True)
    return done


_trainer_mod.Trainer.resume = _resume_reseed_ema

if __name__ == "__main__":
    _train.main()
