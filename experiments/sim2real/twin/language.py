"""Sparse Qwen3-VL calls for identity registration and declarative goal binding.

This module imports neither a trained action head nor an arm driver. Its public
outputs contain semantic goals, never Cartesian coordinates or joint values.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from time import perf_counter

from .params import describe as describe_controls, validate_params
from .semantics import SHAKE, VICTORY, choose_controls, consequence, explicit_cycles, questions, reference_unclear, verify, verify_controls, veto


LABELS = {"yellow_cube":"黄色小方块", "cardboard_box":"棕色快递盒"}
OUTCOMES = {"above":"夹爪在目标正上方朝下", "hold":"把目标拿起来并保持夹持",
            "present":"把目标拿起并递到仿真交接区，继续夹持", "restore":"拿起后放回原处"}
FIELDS = {"task","instance_id","trigger","cycles","axis","question","controller","params"}
REQUIRED_FIELDS = {"task","instance_id","trigger","cycles","axis","question"}


@dataclass(frozen=True)
class Decision:
    task: str
    instance_id: object = None
    trigger: str = "now"
    cycles: int = 0
    axis: str = "auto"
    question: object = None
    controller: str = "auto"
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.task in OUTCOMES:
            validate_params(self.controller, self.params)
        elif self.controller != "auto" or self.params:
            raise ValueError("非执行分支不能携带控制方案或参数")

    @property
    def executable(self):
        return self.task in OUTCOMES

    def describe(self):
        if not self.executable:
            return self.question or "无可执行的目标"
        trigger = "看到剪刀手后才" if self.trigger == "victory" else "现在"
        controls = describe_controls(self.controller, self.params)
        suffix = f"（{controls}）" if controls else ""
        if self.task=="above":
            return f"{trigger}将夹爪指向 {self.instance_id} 的正上方{suffix}"
        direction = {"x":"前后","y":"左右","z":"上下","auto":""}[self.axis]
        motion = f"，{direction}晃动{self.cycles}次" if self.cycles else ""
        end = {"hold":"", "restore":"，再放回原处","present":"，再递给用户"}[self.task]
        return f"{trigger}拿起 {self.instance_id}{motion}{end}{suffix}"


def _unique(pairs):
    result = dict(pairs)
    if len(result)!=len(pairs):
        raise ValueError("字段重复")
    return result


def parse(raw, valid_ids):
    spec = json.loads(raw,object_pairs_hook=_unique)
    if (type(spec) is not dict or not REQUIRED_FIELDS <= set(spec) <= FIELDS):
        raise ValueError("目标格式不完整")
    spec.setdefault("controller","auto")
    spec.setdefault("params",{})
    d = Decision(**spec)
    if (type(d.task) is not str or d.task not in (*OUTCOMES,"none","ask") or
            d.trigger not in ("now","victory") or type(d.cycles) is not int
            or not 0<=d.cycles<=4 or d.axis not in ("auto","x","y","z")
            or (not d.cycles and d.axis!="auto") or (d.task=="above" and d.cycles)):
        raise ValueError("无法表达该目标或条件")
    if d.task=="ask":
        if (type(d.question) is not str or not 1<len(d.question)<=48
                or d.question[-1] not in "?？" or "\n" in d.question):
            raise ValueError("需要具体的澄清问句")
    elif d.question is not None:
        raise ValueError("目标与问句冲突")
    if d.executable:
        if type(d.instance_id) is not str or d.instance_id not in valid_ids:
            raise ValueError("没有当前实例授权")
    elif d.instance_id is not None or d.trigger!="now" or d.cycles:
        raise ValueError("非执行分支不能携带指令")
    return d


@dataclass(frozen=True)
class Identity:
    instance_id: str
    label: str
    x: float
    generation: int

    @property
    def key(self):
        return self.instance_id,self.generation


def listing(identities):
    return "；".join(f"{o.instance_id}={LABELS[o.label]}"
                     for o in sorted(identities,key=lambda o:o.x)) or "空"


@contextmanager
def local_model(size):
    if "." in __package__:
        from ..model_lifecycle import model_slot
    else:
        from model_lifecycle import model_slot
    with model_slot():
        qwen = Qwen(size)
        try:
            yield qwen
        finally:
            # The name in "with ... as model" outlives this context. Release
            # weights before unlocking so a later model fits on the same GPU.
            import gc
            import torch
            qwen.model = qwen.processor = None
            gc.collect()
            torch.cuda.empty_cache()


class Qwen:
    """Local-only, one locked model per process. No downloads at runtime."""
    @classmethod
    def from_policy(cls, policy):
        """Reuse the chat worker's loaded model for typed task selection."""
        reader = cls.__new__(cls)
        reader.model, reader.processor = policy.model, policy.processor
        reader.size, reader.calls = policy.model_size, []
        return reader

    def __init__(self, size):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        if size not in ("2b","4b") or not torch.cuda.is_available():
            raise RuntimeError("本地 Qwen 需要 CUDA 和 2b 或 4b 模型。离线几何测试可用 --demo")
        path = Path.home()/f".cache/z1-models/Qwen3-VL-{size.upper()}-Instruct"
        options = {}
        if size=="4b":
            from transformers import BitsAndBytesConfig
            options.update(device_map={"":0},quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=["visual","lm_head"]))
        self.processor = AutoProcessor.from_pretrained(path,local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path,dtype=torch.bfloat16,local_files_only=True,**options).eval()
        if size=="2b":
            self.model.to("cuda")
        self.calls = []
        self.size = size

    def generate(self, purpose, system, text, rgb=None, *, tokens=128):
        import torch
        from PIL import Image
        start = perf_counter()
        content = []
        if rgb is not None:
            content.append({"type":"image","image":Image.fromarray(rgb)})
        content.append({"type":"text","text":text})
        messages = [{"role":"system","content":[{"type":"text","text":system}]},
                    {"role":"user","content":content}]
        batch = self.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                   return_dict=True,return_tensors="pt").to("cuda")
        with torch.inference_mode():
            result = self.model.generate(**batch,max_new_tokens=tokens,do_sample=False,
                                         temperature=None,top_p=None,top_k=None)
        raw = self.processor.decode(result[0,batch.input_ids.shape[1]:],skip_special_tokens=True).strip()
        self.calls.append(dict(purpose=purpose,prompt=text,raw=raw,
                               elapsed_s=round(perf_counter()-start,3)))
        return raw

    def identify(self, rgb, roi):
        import cv2
        x,y,u,v = roi
        gap = max(u-x,v-y)*.12
        crop = rgb[max(0,int(y-gap)):int(v+gap+1),max(0,int(x-gap)):int(u+gap+1)]
        if crop.size == 0:
            return None
        crop = cv2.resize(crop,None,fx=240/max(crop.shape[:2]),fy=240/max(crop.shape[:2]),
                          interpolation=cv2.INTER_CUBIC)
        raw = self.generate("identity","看图分类。忽略蓝色桌面和黑白贴纸。只答一个字母。"
                            "A 棕色扁长的纸箱，B 黄色的正方体，C 其他。","识别主要物体",crop,tokens=5)
        return {"B":"yellow_cube","A":"cardboard_box"}.get(raw)

    def ask(self, text, identities, reason):
        question = self.generate("clarification","请针对当前歧义向用户提一个简短中文问题，"
                                 "不要假定动作已执行，只输出一个不超过30字的问句。",
                                 f"场景从左到右为 {listing(identities)}。请求 {text}。需要澄清 {reason}",tokens=46)
        if not 1<len(question)<=48 or question[-1] not in "?？" or "\n" in question:
            question = "你想操作哪个物体，最后希望它停在哪里？"
        return Decision("ask",question=question)

    def arbitrate(self, text, labels, index, options):
        """Resolve a disagreement with the full request and current spatial ordering."""
        meanings = ("移动夹爪，指向物品的上方，物品不动","提起物品，保留在夹爪中",
                    "递给用户","取出后放回原地","不做上述动作")
        if len(labels)==2:
            order = f"画面里左边是{labels[0]}，右边是{labels[1]}"
        else:
            order = "画面从左到右为"+"、".join(labels)
        answer = self.generate("arbitrate","理解用户发给机器人的要求。只确认最终目标。"
            "假设触发条件满足并完成中间的晃动等操作，最后应达到哪个选项所述的状态？"
            "不需要逐字相同，给我意味着递给说话人。只输出一项字母。",
            f"{order}。用户指向{labels[index]}。原话「{text}」。A {meanings[options[0]]}。"
            f" B {meanings[options[1]]}。C 意图不清。",tokens=4)
        return options["AB".index(answer)] if answer in ("A","B") else None

    def _slots(self, text, prompts):
        # Use Qwen's own vocabulary logits, constrained to one allowed categorical
        # value per field. These are relative scores, not calibrated probabilities.
        import torch
        start = perf_counter()
        tok = self.processor.tokenizer
        letters = "ABCDEFGH"
        token_ids = [tok.encode(c,add_special_tokens=False) for c in letters]
        if any(len(ids)!=1 for ids in token_ids):
            raise ValueError("语义字段需要单 token 选项")
        messages = [[{"role":"system","content":[{"type":"text","text":q+"只回答一个大写字母。"}]},
                     {"role":"user","content":[{"type":"text","text":"用户请求："+text}]}]
                    for q,n in prompts.values()]
        strings = [self.processor.apply_chat_template(m,tokenize=False,add_generation_prompt=True)
                   for m in messages]
        previous = tok.padding_side
        try:
            tok.padding_side = "left"
            batch = tok(strings,padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
        finally:
            tok.padding_side = previous
        with torch.inference_mode():
            logits = self.model(**batch,use_cache=False,logits_to_keep=1).logits
            scores = logits[:,-1,[v[0] for v in token_ids]].float()
        slots = {}
        report = {}
        for row,(key,(_,limit)) in zip(scores,prompts.items()):
            weights = row[:limit].softmax(-1).cpu().tolist()
            index = max(range(limit),key=weights.__getitem__)
            slots[key] = index
            report[key] = dict(letter=letters[index],weights=[round(x,5) for x in weights])
        self.calls.append(dict(purpose="slots",prompt=text,raw=report,
                               elapsed_s=round(perf_counter()-start,3)))
        return slots

    def decide(self, text, rgb, identities):
        if veto(text,identities):
            return Decision("none")
        ordered = sorted(identities,key=lambda o:o.x)
        labels = [LABELS[o.label] for o in ordered]
        if not labels or len(labels)>6:
            return Decision("none")
        prompts = questions(labels)
        slots = self._slots(text,prompts)
        control_slots = {k: slots[k] for k in ("controller","horizon","rate","samples") if k in slots}
        clause = consequence(text)
        if clause!=text and VICTORY.search(text):
            # Decode what should hold *after* the cue, preserving the original trigger.
            trigger = slots["trigger"]
            slots = self._slots(clause,prompts)
            slots["trigger"] = trigger
        slots.update(control_slots)
        index = slots["instance_id"]
        outcome = slots["task"] if self.size=="4b" else slots["final"]
        if reference_unclear(text):
            return self.ask(text,ordered,"请确认物体名称或编号")
        # An oscillation requires holding the object. A conflicting "hover" or
        # two non-action votes must not be turned into a handover by arbitration.
        if (index<len(ordered) and slots["trigger"]!=2 and slots["oscillation"] and SHAKE.search(text)
                and (slots["final"]==0 or slots["task"]==slots["final"]==4)):
            return self.ask(text,ordered,"需要确认是否拿起晃动，以及晃动后的放置要求")
        if index>len(ordered) or slots["trigger"]==2 or (slots["task"]==slots["final"]==4):
            return Decision("none")
        if index==len(ordered):
            available = self.generate("grounding","核对指代。A 指令明确点名了清单外的东西。"
                "B 用户没说具体哪一个，或清单中有可能的对应物。只答 A 或 B。",
                f"可见清单 {listing(ordered)}。用户原话「{text}」",tokens=3)
            if available=="A":
                return Decision("none")
            return self.ask(text,ordered,"请用户明确指出要操作清单中的哪一个物体")
        item = ordered[index]
        if labels.count(labels[index])>1:
            return self.ask(text,ordered,"同类物体有多个，需要指定唯一的实例编号")
        if self.size=="2b" and outcome==2 and slots["task"]!=outcome:
            return self.ask(text,ordered,"需要确认是仅拿起，还是要交给人")
        if slots["task"]!=slots["final"] and self.size=="4b":
            outcome = self.arbitrate(text,labels,index,(slots["task"],slots["final"]))
            if outcome is None:
                return self.ask(text,ordered,"需要确认期望的最终状态")
        if outcome==4:
            return Decision("none")
        oscillation = slots["oscillation"] and (outcome!=0 or SHAKE.search(text))
        cycles = slots["cycles"] if oscillation else 0
        count = explicit_cycles(text)
        if oscillation and count is not None:
            if count<0:
                return self.ask(text,ordered,"需要单一、明确的晃动次数")
            if count>4 or count==0:
                return Decision("none")
            cycles = count
        if cycles>4 or (oscillation and cycles==0):
            return self.ask(text,ordered,"需要明确晃动次数")
        direction = ("auto","y","z","x")[slots["axis"]] if cycles else "auto"
        try:
            controller, params = choose_controls(text, slots)
            spec = Decision(("above","hold","present","restore")[outcome],item.instance_id,
                            ("now","victory")[slots["trigger"]],cycles,direction,
                            controller=controller,params=params)
            decision = parse(json.dumps(asdict(spec)),[o.instance_id for o in ordered])
        except ValueError as exc:
            return self.ask(text,ordered,str(exc))
        issue = verify(text,decision,item) or verify_controls(text,decision)
        if issue:
            return self.ask(text,ordered,issue)
        return decision
