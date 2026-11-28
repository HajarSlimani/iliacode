import json
import math
import random
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MOTEUR, SORTIE = sys.argv[1], sys.argv[2]

# ---- réglages ----
RANG = 16
ALPHA = 32            # 2 x RANG
DROPOUT = 0.05
EPOQUES = 4
LR = 2e-4
ACCUMULATION = 4      # 4 paires par pas d'Adam
FICHIERS = ["paires.json"]

tokeniseur = AutoTokenizer.from_pretrained(MOTEUR)
moteur = AutoModelForCausalLM.from_pretrained(MOTEUR, torch_dtype=torch.bfloat16, device_map="cuda")
moteur.config.use_cache = False
moteur.gradient_checkpointing_enable()
moteur.enable_input_require_grads()

config = LoraConfig(
    r=RANG,
    lora_alpha=ALPHA,
    lora_dropout=DROPOUT,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
moteur = get_peft_model(moteur, config)
entraines = [p for p in moteur.parameters() if p.requires_grad]
for p in entraines:
    p.data = p.data.float()
print("paramètres entraînés", sum(p.numel() for p in entraines))


def exemple(paire):
    demande = tokeniseur.apply_chat_template(
        [{"role": "user", "content": paire["demande"]}], tokenize=False, add_generation_prompt=True)
    ids_demande = tokeniseur(demande)["input_ids"]
    ids = tokeniseur(demande + paire["reponse"] + "<|im_end|>")["input_ids"]
    cibles = [-100] * len(ids_demande) + ids[len(ids_demande):]
    return torch.tensor([ids]).cuda(), torch.tensor([cibles]).cuda()


paires = []
for fichier in FICHIERS:
    paires += json.load(open(fichier, encoding="utf-8"))
print("paires", len(paires))

pas_total = EPOQUES * math.ceil(len(paires) / ACCUMULATION)
pas_chauffe = max(1, int(0.05 * pas_total))


def facteur(pas):
    if pas < pas_chauffe:
        return (pas + 1) / pas_chauffe
    progres = (pas - pas_chauffe) / max(1, pas_total - pas_chauffe)
    return 0.5 * (1 + math.cos(math.pi * progres))


adam = torch.optim.AdamW(entraines, lr=LR, weight_decay=0.0)
planning = torch.optim.lr_scheduler.LambdaLR(adam, facteur)

random.seed(0)
moteur.train()
for epoque in range(EPOQUES):
    random.shuffle(paires)
    pertes = []
    for i, paire in enumerate(paires, start=1):
        ids, cibles = exemple(paire)
        perte = moteur(input_ids=ids, labels=cibles).loss
        (perte / ACCUMULATION).backward()
        pertes.append(perte.item())
        if i % ACCUMULATION == 0 or i == len(paires):
            torch.nn.utils.clip_grad_norm_(entraines, 1.0)
            adam.step()
            planning.step()
            adam.zero_grad()
    print(f"époque {epoque + 1}, perte moyenne {sum(pertes) / len(pertes):.3f}")

for p in entraines:
    p.data = p.data.to(torch.float16)
moteur.save_pretrained(SORTIE)
print("adaptateur enregistré dans le dossier", SORTIE)
