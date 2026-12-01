"""Training engine: CUDA-first, resumable, streaming, Brain v1 compatible."""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from dataset import build_vocab, iter_batches
from model import BrainMLP

BRAIN_FORMAT = "ScratchAiLearnAddition.Brain"


def cuda_report() -> dict:
    available = torch.cuda.is_available()
    info = {"available": available, "name": "", "memory_total": 0, "memory_free": 0,
            "torch": torch.__version__, "cuda": torch.version.cuda or ""}
    if available:
        info["name"] = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        info["memory_total"], info["memory_free"] = int(total), int(free)
    return info


def load_brain(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        brain = json.load(f)
    if brain.get("format") != BRAIN_FORMAT or brain.get("formatVersion") != 1:
        raise ValueError("Файл не является BrainLabsAi Brain v1 JSON.")
    vocab, model = brain.get("vocab"), brain.get("model")
    if not isinstance(vocab, list) or not isinstance(model, dict):
        raise ValueError("В Brain JSON отсутствуют vocab или model.")
    if not 5 <= len(vocab) <= 1200:
        raise ValueError("Размер словаря Brain должен быть от 5 до 1200.")
    if vocab[:5] != ["<pad>", "<unk>", "<eos>", "<user>", "<assistant>"]:
        raise ValueError("Первые пять токенов Brain должны быть специальными токенами BrainLabsAi.")
    if len(set(vocab)) != len(vocab):
        raise ValueError("В словаре Brain обнаружены повторяющиеся токены.")
    for key in ("embeddings", "W1", "b1", "W2", "b2"):
        if key not in model:
            raise ValueError(f"В Brain JSON отсутствует параметр {key}.")
    for field, low, high in (("contextSize",1,12),("embeddingSize",1,48),("hiddenSize",1,128)):
        if not low <= int(model.get(field,0)) <= high:
            raise ValueError(f"Некорректный параметр модели: {field}.")
    if int(model.get("vocabSize",len(vocab))) != len(vocab):
        raise ValueError("Размер vocab не совпадает с vocabSize.")
    return brain


def _brain_model(model: BrainMLP, optimizer: torch.optim.Optimizer, vocab: list[str],
                 steps: int, loss: float, lr: float) -> dict:
    names = {"embeddings":"embedding.weight","W1":"fc1.weight","b1":"fc1.bias",
             "W2":"fc2.weight","b2":"fc2.bias"}
    weights, moments, variances = {}, {}, {}
    adam_step = 0
    for key, name in names.items():
        parameter = dict(model.named_parameters())[name]
        weights[key] = parameter.detach().cpu().tolist()
        state = optimizer.state.get(parameter,{})
        moments[key] = state.get("exp_avg",torch.zeros_like(parameter)).detach().cpu().tolist()
        variances[key] = state.get("exp_avg_sq",torch.zeros_like(parameter)).detach().cpu().tolist()
        raw_step = state.get("step",0)
        if torch.is_tensor(raw_step): raw_step = raw_step.item()
        adam_step = max(adam_step,int(raw_step))
    config = model.brain_config
    return {"format":BRAIN_FORMAT,"formatVersion":1,"vocab":vocab,"contextSize":model.context_size,
            "model":{"version":1,**config,**weights,"m":moments,"vAdam":variances,"t":adam_step},
            "training":{"steps":int(steps),"loss":float(loss),"trainLoss":float(loss),
                        "validationLoss":0.0,"learningRate":float(lr)},
            "settings":{"systemPrompt":""}}


def export_brain(path: str | Path, model: BrainMLP, optimizer: torch.optim.Optimizer,
                 vocab: list[str], steps: int, loss: float, lr: float) -> None:
    target=Path(path); target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix(target.suffix+".tmp")
    with temporary.open("w",encoding="utf-8",newline="\n") as f:
        json.dump(_brain_model(model,optimizer,vocab,steps,loss,lr),f,ensure_ascii=False,separators=(",",":"))
    temporary.replace(target)


def _import_weights(brain: dict, model: BrainMLP, optimizer: torch.optim.Optimizer) -> int:
    src=brain["model"]
    names={"embeddings":"embedding.weight","W1":"fc1.weight","b1":"fc1.bias","W2":"fc2.weight","b2":"fc2.bias"}
    params=dict(model.named_parameters())
    step=int(src.get("t",0) or 0)
    with torch.no_grad():
        for key,name in names.items():
            p=params[name]
            value=torch.as_tensor(src[key],dtype=p.dtype,device=p.device)
            if tuple(value.shape)!=tuple(p.shape): raise ValueError(f"Форма параметра {key} не совпадает.")
            p.copy_(value)
            m=(src.get("m") or {}).get(key); v=(src.get("vAdam") or {}).get(key)
            if m is not None and v is not None:
                optimizer.state[p]={"step":torch.tensor(float(step)),
                    "exp_avg":torch.as_tensor(m,dtype=p.dtype,device=p.device).clone(),
                    "exp_avg_sq":torch.as_tensor(v,dtype=p.dtype,device=p.device).clone()}
    return int((brain.get("training") or {}).get("steps",step))


def save_checkpoint(path: Path, model, optimizer, vocab, config, epoch, step_in_epoch,
                    steps, loss, lr, dataset_signature):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"vocab":vocab,
        "config":config,"epoch":epoch,"step_in_epoch":step_in_epoch,"steps":steps,
        "loss":loss,"lr":lr,"dataset_signature":dataset_signature},tmp)
    os.replace(tmp,path)


def train(config: dict, emit: Callable[[dict],None], stop_event, pause_event) -> None:
    """Worker-thread entry point. Never touches Qt widgets."""
    paths=[Path(x) for x in config["data_paths"]]
    if not paths: raise ValueError("Добавь хотя бы один датасет.")
    if any(not p.is_file() for p in paths): raise FileNotFoundError("Один из датасетов не найден.")
    signature=[(str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
    output=Path(config["output_dir"]); output.mkdir(parents=True,exist_ok=True)
    checkpoint_path=output/"latest.pt"; export_path=output/"nons-brain-trained.json"
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config.get("require_cuda",True) and device.type!="cuda":
        raise RuntimeError("CUDA недоступна. Обучение не запущено на CPU. Проверь CUDA PyTorch и check_gpu.")
    torch.manual_seed(int(config["seed"]))
    if device.type=="cuda":
        torch.cuda.manual_seed_all(int(config["seed"]))
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        try: torch.set_float32_matmul_precision("high")
        except Exception: pass
    emit({"type":"status","device":str(device),"gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU"})
    resume=config.get("resume_path","")
    import_path=config.get("import_brain","")
    checkpoint=None; imported=None
    if resume:
        checkpoint=torch.load(resume,map_location="cpu",weights_only=False)
        vocab=checkpoint["vocab"]; model_config=checkpoint["config"]
        if checkpoint.get("dataset_signature")!=signature:
            raise ValueError("Файлы датасета изменились с момента checkpoint. Выбери исходные файлы.")
    elif import_path:
        imported=load_brain(import_path); vocab=imported["vocab"]; bm=imported["model"]
        model_config={"context":int(bm["contextSize"]),"embedding":int(bm["embeddingSize"]),
                      "hidden":int(bm["hiddenSize"]),"vocab_size":len(vocab)}
    else:
        emit({"type":"status","message":"Первый проход: строю словарь, читаю файлы потоково…"})
        def vocab_progress(records,done,total):
            emit({"type":"scan","records":records,"fraction":done/max(1,total)})
        vocab,records=build_vocab(paths,max_vocab=int(config["vocab_limit"]),
                                  max_records=int(config.get("max_records",0)),progress=vocab_progress)
        model_config={"context":int(config["context"]),"embedding":int(config["embedding"]),
                      "hidden":int(config["hidden"]),"vocab_size":len(vocab)}
        emit({"type":"status","message":f"Словарь готов: {len(vocab):,} токенов; записей: {records:,}"})
    model=BrainMLP(len(vocab),model_config["context"],model_config["embedding"],model_config["hidden"]).to(device)
    lr=float(config["learning_rate"])
    if imported:
        imported_lr=(imported.get("training") or {}).get("learningRate")
        if imported_lr and lr==0: lr=float(imported_lr)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr,betas=(0.9,0.999),eps=1e-8)
    epoch=0; skip_batches=0; steps=0; last_loss=0.0
    if checkpoint:
        model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
        lr=float(optimizer.param_groups[0]["lr"])
        epoch=int(checkpoint["epoch"]); skip_batches=int(checkpoint["step_in_epoch"])
        steps=int(checkpoint["steps"]); last_loss=float(checkpoint["loss"])
        lr=float(optimizer.param_groups[0]["lr"])
    elif imported:
        steps=_import_weights(imported,model,optimizer)
    config_model={**model_config}
    batch_size=int(config["batch_size"]); epochs=int(config["epochs"])
    max_steps=int(config.get("max_steps",0)); run_steps=0; started=time.monotonic(); final_cursor=skip_batches
    emit({"type":"ready","vocab":len(vocab),"steps":steps,"epoch":epoch,"device":str(device)})
    while not stop_event.is_set() and (epochs==0 or epoch<epochs) and (not max_steps or run_steps<max_steps):
        model.train()
        batches=iter_batches(paths,vocab,model.context_size,batch_size,
            seed=int(config["seed"])+epoch,shuffle_buffer=int(config["shuffle_buffer"]),
            max_records=int(config.get("max_records",0)))
        epoch_loss=0.0; epoch_count=0; batch_index=0; partial_epoch=False; epoch_exhausted=False
        for x_rows,y_rows,weights in batches:
            if stop_event.is_set(): break
            while pause_event.is_set() and not stop_event.is_set():
                time.sleep(0.1)
            if stop_event.is_set(): break
            if batch_index<skip_batches:
                batch_index+=1; continue
            x=torch.as_tensor(x_rows,dtype=torch.long,device=device)
            y=torch.as_tensor(y_rows,dtype=torch.long,device=device)
            w=torch.as_tensor(weights,dtype=torch.float32,device=device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            per_item=F.cross_entropy(logits,y,reduction="none")
            loss=(per_item*w).mean()
            loss.backward()
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.grad is not None: parameter.grad.clamp_(-5.0,5.0)
            optimizer.step()
            last_loss=float(loss.detach().item())
            epoch_loss+=last_loss; epoch_count+=1; steps+=1; run_steps+=1; batch_index+=1
            if steps % int(config["log_every"])==0:
                elapsed=max(1e-6,time.monotonic()-started)
                speed=run_steps/elapsed
                memory=torch.cuda.memory_allocated(device) if device.type=="cuda" else 0
                emit({"type":"progress","steps":steps,"run_steps":run_steps,"epoch":epoch+1,
                    "loss":last_loss,"avg_loss":epoch_loss/max(1,epoch_count),"speed":speed,
                    "elapsed":elapsed,"gpu_memory":int(memory),"lr":lr,
                    "epoch_batches":epoch_count,"message":""})
            if steps % int(config["save_every_steps"])==0:
                save_checkpoint(checkpoint_path,model,optimizer,vocab,config_model,epoch,batch_index,
                                steps,last_loss,lr,signature)
                emit({"type":"saved","path":str(checkpoint_path),"steps":steps})
            if max_steps and run_steps>=max_steps:
                partial_epoch=True
                break
        else:
            epoch_exhausted=True
        if stop_event.is_set() and not epoch_exhausted:
            partial_epoch=True
        final_cursor=batch_index if partial_epoch else 0
        if epoch_count:
            if not partial_epoch:
                epoch+=1
            elapsed=max(1e-6,time.monotonic()-started)
            memory=torch.cuda.memory_allocated(device) if device.type=="cuda" else 0
            emit({"type":"progress","steps":steps,"run_steps":run_steps,"epoch":epoch or 1,
                "loss":last_loss,"avg_loss":epoch_loss/max(1,epoch_count),
                "speed":run_steps/elapsed,"elapsed":elapsed,"gpu_memory":int(memory),
                "lr":lr,"epoch_batches":epoch_count,"message":""})
            save_checkpoint(checkpoint_path,model,optimizer,vocab,config_model,epoch,
                            final_cursor,steps,last_loss,lr,signature)
            export_brain(export_path,model,optimizer,vocab,steps,last_loss,lr)
            emit({"type":"epoch","epoch":epoch,"loss":epoch_loss/max(1,epoch_count),
                  "steps":steps,"checkpoint":str(checkpoint_path),"export":str(export_path)})
        skip_batches=0
        if epoch_count==0:
            if skip_batches:
                # A step limit may have landed on the final batch; advance safely on resume.
                epoch+=1; skip_batches=0; final_cursor=0
                save_checkpoint(checkpoint_path,model,optimizer,vocab,config_model,epoch,0,steps,last_loss,lr,signature)
                continue
            break
        if epochs and epoch>=epochs: break
        if partial_epoch or (max_steps and run_steps>=max_steps): break
    # Always write a final safe checkpoint and compatible Brain export after any completed update.
    if run_steps:
        save_checkpoint(checkpoint_path,model,optimizer,vocab,config_model,epoch,final_cursor,steps,last_loss,lr,signature)
        export_brain(export_path,model,optimizer,vocab,steps,last_loss,lr)
    emit({"type":"finished","steps":steps,"run_steps":run_steps,"loss":last_loss,
          "stopped":stop_event.is_set(),"checkpoint":str(checkpoint_path) if run_steps else "",
          "export":str(export_path) if run_steps else ""})
