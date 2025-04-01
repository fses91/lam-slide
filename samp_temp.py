import os

import lightning as pl
from dotenv import load_dotenv
from hydra.utils import instantiate

from src.utils.logging_utils import load_run_config_from_wb
from src.utils.utils import load_ckpt_path, load_class

load_dotenv()

RUN_ID = "znxj9x81"
PROJECT = "h36m-second-stage"
ENTITY = os.environ["WANDB_ENTITY"]
DEVICE = 4

cfg = load_run_config_from_wb(entity=ENTITY, project=PROJECT, run_id=RUN_ID)
cfg.data.batch_size = 256
cfg.data.joints = 22

datamodule = instantiate(cfg.data)
checkpoint = load_ckpt_path(cfg.callbacks.model_checkpoint.dirpath, last=True)

model = load_class(cfg.model._target_).load_from_checkpoint(
    checkpoint,
    map_location="cpu",
    sampling_method="ODE",
    sampling_kwargs={
        "sampling_method": "dopri5",
        "num_steps": 10,  # TODO Change back to 10 after debugging
    },
    K=5,  # TODO Change back to 5 after debuggin
)
model.freeze()
model.float()
model.eval()
model.to(DEVICE)

pl.seed_everything(43)
trainer = pl.Trainer(
    devices=[DEVICE],
)
trainer.test(model, dataloaders=datamodule)
