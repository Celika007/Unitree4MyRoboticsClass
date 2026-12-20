"""Train and evaluate an RGB/text skill policy on counterfactual MuJoCo scenes."""
import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import mujoco as mj
import numpy as np
import torch
from torch import nn

from language import Router, TEST, expected, training_phrases
from run import PUSH, make_model, initialize

CHECKPOINT = Path(__file__).with_name("z1_skill_router.pt")
SCENES = ("empty","pick","push","both")
SKILLS = ("reject","pick","push")


class SkillPolicy(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.vocabulary = vocabulary
        self.visual = nn.Sequential(nn.Conv2d(3,16,1), nn.ReLU(), nn.Conv2d(16,16,1), nn.ReLU())
        self.visual_head = nn.Linear(16, 2)
        self.text = nn.Sequential(nn.Linear(len(vocabulary),32), nn.Tanh())
        self.intent_head = nn.Linear(32,4)
        self.action = nn.Sequential(nn.Linear(6,24), nn.Tanh(), nn.Linear(24,3))

    def words(self, phrase):
        tokens = Router.tokens(phrase)
        return torch.tensor([word in tokens for word in self.vocabulary],dtype=torch.float32)

    @staticmethod
    def pixels(rgb):
        small = cv2.resize(rgb,(112,80),interpolation=cv2.INTER_AREA)
        return torch.from_numpy(small.copy()).permute(2,0,1).float()/255.

    def forward(self, image, words):
        # Max pooling retains evidence from objects that occupy few pixels.
        objects = self.visual_head(self.visual(image).amax(dim=(2,3)))
        intent = self.intent_head(self.text(words))
        logits = self.action(torch.cat([objects.sigmoid(),intent.softmax(1)], dim=1))
        return logits, objects, intent

    @torch.inference_mode()
    def select(self, phrase, rgb):
        logits,_,_ = self(self.pixels(rgb)[None], self.words(phrase)[None])
        return SKILLS[logits.argmax(1).item()]


def layouts(seeds, gripper="parallel", second_view=False):
    # Both fixtures and goals stay visible for every label. Only objects change.
    model = make_model(PUSH,mixed=True,gripper=gripper)
    with mj.Renderer(model,height=160,width=224) as renderer:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            data,_ = initialize(model,PUSH,seed)
            data.qpos[0] += rng.uniform(-.20,.20)
            data.qpos[1] += rng.uniform(-.1,.1)
            for name in ("tee_free","cube_free"):
                data.joint(name).qpos[:2] += rng.uniform(-.018,.018,2)
            model.light_diffuse[0] = rng.uniform(.48,.88,3)
            initial = data.qpos.copy()
            for scene in SCENES:
                data.qpos[:] = initial
                for name,skill in (("tee_free","push"),("cube_free","pick")):
                    if scene not in (skill,"both"):
                        data.joint(name).qpos[0] += 3.
                mj.mj_forward(model,data)
                renderer.update_scene(data,camera="observer")
                image = renderer.render().copy()
                if second_view:
                    renderer.update_scene(data,camera="front_observer")
                    image = (image, renderer.render().copy())
                yield seed,scene,image


def train():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    phrases = training_phrases()
    vocabulary = sorted(set.union(*(Router.tokens(p) for group in phrases.values() for p in group)))
    net = SkillPolicy(vocabulary)
    examples = [(label,net.words(p)) for label,group in phrases.items() for p in group]
    words = torch.stack([x for _,x in examples])
    intents = list(phrases)
    labels = torch.tensor([intents.index(label) for label,_ in examples])
    images, scenes = [], []
    for _,scene,rgb in layouts(range(48)):
        images.append(net.pixels(rgb))
        scenes.append(scene)
    images = torch.stack(images)
    present = torch.tensor([[scene in ("pick","both"),scene in ("push","both")] for scene in scenes]).float()
    target = torch.tensor([[SKILLS.index(expected(label,s)) for label in intents] for s in scenes])
    # Balance the four intent classes even though they have different vocabularies.
    indices = [np.flatnonzero(labels.numpy()==i) for i in range(len(intents))]
    opt = torch.optim.Adam(net.parameters(),lr=.004)
    for _ in range(650):
        ii = rng.integers(len(images),size=24)
        wi = np.array([rng.choice(indices[i]) for i in rng.integers(4,size=24)])
        action, objects, intent = net(images[ii],words[wi])
        loss = (nn.functional.cross_entropy(action,target[ii,labels[wi]])
                + nn.functional.binary_cross_entropy_with_logits(objects,present[ii])
                + nn.functional.cross_entropy(intent,labels[wi]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save({"vocabulary":vocabulary,"state":net.state_dict()},CHECKPOINT)


def load_router():
    torch.set_num_threads(1)
    checkpoint = torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
    model = SkillPolicy(checkpoint["vocabulary"])
    model.load_state_dict(checkpoint["state"])
    return model.eval()


def evaluate():
    learned = load_router()
    baseline = Router()
    writer = csv.writer(sys.stdout)
    writer.writerow(["seed","scene","phrase","label","learned","baseline"])
    for seed,scene,image in layouts(range(400,410)):
        for intent,group in TEST.items():
            for phrase in group:
                writer.writerow([seed,scene,phrase,expected(intent,scene),
                                 learned.select(phrase,image),baseline.select(phrase,image)])


def evaluate_native_views():
    model = load_router()
    writer = csv.writer(sys.stdout)
    writer.writerow(["seed","scene","phrase","expected","single","second_look"])
    for seed, scene, (side, front) in layouts(range(400,410), "unitree", second_view=True):
        for intent, phrases in TEST.items():
            for phrase in phrases:
                first = model.select(phrase,side)
                choice = model.select(phrase,front) if first == "reject" else first
                writer.writerow([seed,scene,phrase,expected(intent,scene),first,choice])


def benchmark():
    policies = [("learned", load_router()), ("baseline", Router())]
    cached = [(rgb,phrase) for _,_,rgb in layouts([410]) for phrases in TEST.values() for phrase in phrases]
    writer = csv.writer(sys.stdout)
    writer.writerow(["policy","calls","median_ms","p95_ms"])
    for name,policy in policies:
        for rgb,phrase in cached:
            policy.select(phrase,rgb)
        elapsed = []
        for _ in range(10):
            for rgb,phrase in cached:
                start = perf_counter_ns()
                policy.select(phrase,rgb)
                elapsed.append((perf_counter_ns()-start)/1e6)
        writer.writerow([name,len(elapsed),np.median(elapsed),np.quantile(elapsed,.95)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["train","evaluate","benchmark","native_views"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command=="train":
        train()
    elif args.command=="evaluate":
        evaluate()
    elif args.command=="native_views":
        evaluate_native_views()
    else:
        benchmark()
