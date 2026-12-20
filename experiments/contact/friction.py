"""Paired Push-T model mismatch test with online contact parameter identification."""
import argparse
from copy import copy
import csv
import sys

import mujoco as mj
import numpy as np

from run import PUSH, episode, make_model, pose2


def set_friction(model, mu):
    # Give table priority so this coefficient controls table/tee sliding contacts.
    table = model.geom("table").id
    model.geom_priority[table] = 1
    model.geom_friction[table,0] = mu
    return model


class FrictionModel:
    def __init__(self, mode, true_mu):
        self.mode = mode
        self.mu = true_mu if mode=="oracle" else .60
        self.model = set_friction(make_model(PUSH),self.mu)
        self.grid = np.array([.18,.35,.60,.85,1.05])
        self.errors = np.zeros(len(self.grid))
        self.predictions = []
        self.windows = 0

    def update(self, i, data):
        if self.mode != "adaptive" or not 900<=i<=2200:
            return
        if i%100==0:
            current = pose2(data)
            if self.predictions and np.linalg.norm(current[:2]-self.origin[:2])>.001:
                for k,sim in enumerate(self.predictions):
                    set_friction(self.model,self.grid[k])
                    mj.mj_forward(self.model,sim)
                    diff = pose2(sim)-current
                    self.errors[k] += np.linalg.norm(diff[:2]) + .03*abs(np.sin(diff[2]))
                self.windows += 1
                self.mu = self.grid[np.argmin(self.errors)]
            self.origin = current.copy()
            self.predictions = [copy(data) for _ in self.grid]
        for mu,sim in zip(self.grid,self.predictions):
            set_friction(self.model,mu)
            sim.ctrl[:] = data.ctrl
            sim.qfrc_applied[:6] = sim.qfrc_bias[:6]
            mj.mj_step(self.model,sim)
            mj.mj_forward(self.model,sim)
        set_friction(self.model,self.mu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,default=10)
    args = parser.parse_args()
    out=csv.writer(sys.stdout)
    out.writerow(["seed","mode","true_mu","final_mu","windows","coverage","success"])
    for seed in range(200,200+args.seeds):
        mu = .18 if seed%2==0 else 1.05
        actual = set_friction(make_model(PUSH),mu)
        for mode in ("fixed","adaptive","oracle"):
            planner = FrictionModel(mode,mu)
            result = episode(actual,PUSH,"shooting_mpc",seed,identification=planner)
            out.writerow([seed,mode,mu,planner.mu,planner.windows,result[1],result[0]])


if __name__=="__main__":
    main()
