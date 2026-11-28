import json
import math
import os
import random
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

MOTEUR, SORTIE = sys.argv[1], sys.argv[2]
EVAL = sys.argv[3] if len(sys.argv) > 3 else "eval.json"  # demandes jamais vues à l'affinage

# --- réglages ---
R = 16                                   # essais : 8, 16, 32
CIBLES = ["q_proj", "v_proj", "o_proj"]  # k_proj exclu
EPOQUES = 3
ACCUMULATION = 8
LR = 2e-4
MAX_TOKENS = 1024
MAX_NOUVEAUX = 400                       # longueur maximale d'une réponse à la mesure

random.seed(0)
torch.manual_seed(0)

# vérification GPU : le script s'arrête tout de suite si la carte n'est pas visible
assert torch.cuda.is_available(), "GPU introuvable : vérifier nvidia-smi et l'installation de PyTorch (CUDA)"
print("GPU :", torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} Go")

tokeniseur = AutoTokenizer.from_pretrained(MOTEUR)
# Moteur de base : on n'utilise aucun fichier du Instruct. Si le tokeniseur de la base
# n'a pas de gabarit, on met le ChatML de Qwen (mêmes balises <|im_start|>/<|im_end|>).
CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
if tokeniseur.chat_template is None:
    tokeniseur.chat_template = CHATML
print("gabarit utilisé :", "celui du moteur" if tokeniseur.chat_template != CHATML else "ChatML intégré")
ID_FIN = tokeniseur.convert_tokens_to_ids("<|im_end|>")
assert len(tokeniseur("<|im_end|>", add_special_tokens=False)["input_ids"]) == 1, \
    "<|im_end|> doit être un seul token"
print("id de <|im_end|> :", ID_FIN)  # à passer en stop_token_ids au serveur

moteur = AutoModelForCausalLM.from_pretrained(MOTEUR, torch_dtype=torch.bfloat16, device_map="cuda")
moteur.gradient_checkpointing_enable()
moteur.enable_input_require_grads()

moteur = get_peft_model(moteur, LoraConfig(
    r=R, lora_alpha=2 * R, lora_dropout=0.05, target_modules=CIBLES, task_type="CAUSAL_LM"))
moteur.train()  # from_pretrained renvoie un moteur en mode évaluation
entraines = [p for p in moteur.parameters() if p.requires_grad]
for p in entraines:
    p.data = p.data.float()
print("paramètres entraînés", sum(p.numel() for p in entraines))


def exemple(paire):
    demande = tokeniseur.apply_chat_template(
        [{"role": "user", "content": paire["demande"]}], tokenize=False, add_generation_prompt=True)
    ids_demande = tokeniseur(demande, add_special_tokens=False)["input_ids"]
    ids_reponse = tokeniseur(paire["reponse"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(ids_demande) + len(ids_reponse) > MAX_TOKENS:
        return None
    ids = ids_demande + ids_reponse
    cibles = [-100] * len(ids_demande) + ids_reponse
    return torch.tensor([ids]).cuda(), torch.tensor([cibles]).cuda(), len(ids_reponse)


paires = json.load(open("paires.json", encoding="utf-8"))
exemples = [e for e in (exemple(p) for p in paires) if e is not None]
print(f"{len(exemples)} exemples retenus sur {len(paires)} paires")

random.Random(1234).shuffle(exemples)  # validation fixe, comparable entre essais
n_val = max(1, len(exemples) // 10)
validation, entrainement = exemples[:n_val], exemples[n_val:]


def perte_validation():
    moteur.eval()
    somme, n = 0.0, 0
    with torch.no_grad():
        for ids, cibles, n_rep in validation:
            somme += moteur(input_ids=ids, labels=cibles).loss.item() * n_rep
            n += n_rep
    moteur.train()
    return somme / n


pas_total = math.ceil(len(entrainement) / ACCUMULATION) * EPOQUES
adam = torch.optim.AdamW(entraines, lr=LR)
planning = get_cosine_schedule_with_warmup(adam, int(0.05 * pas_total), pas_total)

print(f"perte de validation avant affinage {perte_validation():.3f}")
meilleure_val, meilleur_etat = float("inf"), None
for epoque in range(EPOQUES):
    random.shuffle(entrainement)
    pertes, n_tokens = 0.0, 0
    for debut in range(0, len(entrainement), ACCUMULATION):
        groupe = entrainement[debut:debut + ACCUMULATION]
        n_groupe = sum(n for _, _, n in groupe)
        for ids, cibles, n in groupe:
            perte = moteur(input_ids=ids, labels=cibles).loss
            (perte * n / n_groupe).backward()  # accumulation pondérée par token
            pertes += perte.item() * n
            n_tokens += n
        torch.nn.utils.clip_grad_norm_(entraines, 1.0)
        adam.step()
        planning.step()
        adam.zero_grad()
    val = perte_validation()
    print(f"époque {epoque + 1}, perte entraînement {pertes / n_tokens:.3f}, perte validation {val:.3f}")
    if val < meilleure_val:  # on garde la meilleure époque
        meilleure_val = val
        meilleur_etat = [p.detach().cpu().clone() for p in entraines]

with torch.no_grad():
    for p, sauve in zip(entraines, meilleur_etat):
        p.copy_(sauve.to(p.device))
for p in entraines:
    p.data = p.data.to(torch.float16)
moteur.save_pretrained(SORTIE)
# le gabarit d'affinage est conservé pour servir exactement le même au serveur :
# vllm serve ... --chat-template SORTIE/chat_template.jinja
with open(os.path.join(SORTIE, "chat_template.jinja"), "w", encoding="utf-8") as f:
    f.write(tokeniseur.chat_template)
print("adaptateur enregistré dans le dossier", SORTIE)


# --- mesure intégrée du taux de réponses -------------------------------------
# Un moteur s'est refermé s'il écrit <|im_end|> AVANT la limite de longueur et
# n'ouvre pas de nouveau tour. C'est l'équivalent de finish_reason == "stop" :
# on lit les tokens générés, pas le texte (le serveur retire <|im_end|> du texte).
def generer(demande):
    texte = tokeniseur.apply_chat_template(
        [{"role": "user", "content": demande}], tokenize=False, add_generation_prompt=True)
    ids = tokeniseur(texte, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
    with torch.no_grad():
        sortie = moteur.generate(
            input_ids=ids, max_new_tokens=MAX_NOUVEAUX, do_sample=False,
            eos_token_id=ID_FIN,  # l'arrêt est déclaré explicitement
            pad_token_id=tokeniseur.pad_token_id if tokeniseur.pad_token_id is not None else ID_FIN,
            use_cache=True)
    nouveaux = sortie[0, ids.shape[1]:].tolist()
    reponse = tokeniseur.decode(nouveaux, skip_special_tokens=False)
    if not nouveaux or nouveaux[-1] != ID_FIN:
        return False, "length (n'a pas écrit <|im_end|>)", reponse
    if "<|im_start|>" in reponse:
        return False, "ouvre un nouveau tour", reponse
    return True, "stop", reponse


if os.path.exists(EVAL):
    demandes = [d["demande"] for d in json.load(open(EVAL, encoding="utf-8"))]
    moteur.eval()
    moteur.config.use_cache = True
    fermees = 0
    for demande in demandes:
        ferme, cause, reponse = generer(demande)
        fermees += ferme
        if not ferme:
            print(f"ÉCHEC [{cause}] {demande[:60]!r} -> {reponse[:150]!r}")
    print(f"taux de réponses {fermees}/{len(demandes)} = {fermees / len(demandes):.2f}")
    print("au service, passer stop_token_ids =", [ID_FIN],
          "et lire finish_reason == 'stop' pour la même mesure")
else:
    print(f"{EVAL} introuvable : mesure du taux de réponses ignorée")