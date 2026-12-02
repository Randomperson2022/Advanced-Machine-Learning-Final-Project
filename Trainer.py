from tmrl.networking import Trainer
trainer = Trainer("trackmania2020", agent=TrackManiaAgent(Env))
trainer.train()