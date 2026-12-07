"""Run the Morphi trainer with bounded memory during strict pretrained model construction."""
import contextlib
from unittest.mock import patch

import torch
from accelerate import init_empty_weights
from lerobot.policies.pi05.modeling_pi05 import PaliGemmaWithExpertModel
from lerobot.scripts import lerobot_train as trainer

@contextlib.contextmanager
def pretrained_construction():
    # The Morphi Gemma classes create a stock backbone and then replace it.
    # Delay its parameter allocation until the final module graph is known.
    # Keep real nonpersistent buffers, including rotary frequencies.
    original=PaliGemmaWithExpertModel.__init__
    def initialize(model,*args,**kwargs):
        with init_empty_weights(include_buffers=False):
            original(model,*args,**kwargs)
        model._apply(lambda t:torch.empty_like(t,device="cpu") if t.is_meta else t)
    make_policy=trainer.make_policy
    def checked_policy(*args,**kwargs):
        cfg=kwargs["cfg"]
        if cfg.type!="pi05" or not cfg.pretrained_path:
            return make_policy(*args,**kwargs)
        with patch.object(PaliGemmaWithExpertModel,"__init__",initialize):
            return make_policy(*args,**kwargs)
    with patch.object(trainer,"make_policy",checked_policy):
        yield

if __name__=="__main__":
    with pretrained_construction():
        trainer.main()
