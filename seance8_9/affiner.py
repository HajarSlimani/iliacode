import json
import math
import os
import random
import sys

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

MOTEUR, SORTIE = sys.argv[1], sys.argv[2]
EVAL = sys.argv[3] if len(sys.argv) > 3 else "eval.json"  # demandes jamais vues, jamais dans paires.json

# --- réglages ---
R = 16
CIBLES = ["q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # k_proj exclu
EPOQUES = 4
ACCUMULATION = 8
LR = 2e-4
MAX_TOKENS = 1024
MAX_NOUVEAUX = 400
POIDS_FIN = 3.0          # poids du token <|im_end|> dans la perte (1.0 = comme les autres tokens)
SYSTEME = None           # ex. "Tu es ILIACode ..." ; le MÊME message doit être envoyé au serveur
FILTRER_MAISON = False   # True : ne garder que les paires conformes à est_maison


def est_maison(reponse):
    """À ADAPTER : True si la réponse suit la manière de l'entreprise.
    L'exemple ci-dessous n'est qu'une illustration : remplacez-le par votre critère réel
    et vérifiez qu'il donne 100 % sur vos réponses de référence."""
    if "def test_" in reponse:
        return "assert" in reponse and "unittest" not in reponse and "print(" not in reponse
    return True


random.seed(0)
torch.manual_seed(0)

assert torch.cuda.is_available(), "GPU introuvable : vérifier nvidia-smi et PyTorch (CUDA)"
print("GPU :", torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} Go")

tokeniseur = AutoTokenizer.from_pretrained(MOTEUR)
CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
if tokeniseur.chat_template is None:
    tokeniseur.chat_template = CHATML
print("gabarit utilisé :", "celui du moteur" if tokeniseur.chat_template != CHATML else "ChatML intégré")
ID_FIN = tokeniseur.convert_tokens_to_ids("<|im_end|>")
assert len(tokeniseur("<|im_end|>", add_special_tokens=False)["input_ids"]) == 1, \
    "<|im_end|> doit être un seul token"
print("id de <|im_end|> :", ID_FIN)

moteur = AutoModelForCausalLM.from_pretrained(MOTEUR, torch_dtype=torch.bfloat16, device_map="cuda")
moteur.gradient_checkpointing_enable()
moteur.enable_input_require_grads()

moteur = get_peft_model(moteur, LoraConfig(
    r=R, lora_alpha=2 * R, lora_dropout=0.05, target_modules=CIBLES, task_type="CAUSAL_LM"))
moteur.train()
entraines = [p for p in moteur.parameters() if p.requires_grad]
for p in entraines:
    p.data = p.data.float()
print("paramètres entraînés", sum(p.numel() for p in entraines))


def messages(demande):
    m = [{"role": "user", "content": demande}]
    if SYSTEME:
        m.insert(0, {"role": "system", "content": SYSTEME})
    return m


# --- données ----------------------------------------------------------------
def exemple(paire):
    demande = tokeniseur.apply_chat_template(
        messages(paire["demande"]), tokenize=False, add_generation_prompt=True)
    ids_demande = tokeniseur(demande, add_special_tokens=False)["input_ids"]
    ids_reponse = tokeniseur(paire["reponse"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(ids_demande) + len(ids_reponse) > MAX_TOKENS:
        return None
    ids = ids_demande + ids_reponse
    cibles = [-100] * len(ids_demande) + ids_reponse
    return torch.tensor([ids]).cuda(), torch.tensor([cibles]).cuda(), len(ids_reponse)


paires = json.load(open("paires.json", encoding="utf-8"))
conformes = [est_maison(p["reponse"]) for p in paires]
print(f"paires conformes à la manière maison : {sum(conformes)}/{len(paires)}")
if FILTRER_MAISON:
    paires = [p for p, c in zip(paires, conformes) if c]
exemples = [e for e in (exemple(p) for p in paires) if e is not None]
print(f"{len(exemples)} exemples retenus sur {len(paires)} paires")

random.Random(1234).shuffle(exemples)  # validation fixe, comparable entre essais
n_val = max(1, len(exemples) // 10)
validation, entrainement = exemples[:n_val], exemples[n_val:]


# --- perte : somme pondérée sur les tokens de la réponse ---------------------
def perte_somme(ids, cibles, poids_fin):
    """Renvoie (somme des pertes pondérées, somme des poids). Seuls les tokens de la
    réponse comptent ; le dernier (<|im_end|>) est pondéré par poids_fin."""
    sortie = moteur(input_ids=ids).logits[0, :-1]
    labels = cibles[0, 1:]
    pos = (labels != -100).nonzero()[:, 0]
    ce = F.cross_entropy(sortie[pos].float(), labels[pos], reduction="none")
    poids = torch.ones_like(ce)
    poids[-1] = poids_fin
    return (ce * poids).sum(), poids.sum().item()


def perte_validation():
    moteur.eval()
    somme, n = 0.0, 0.0
    with torch.no_grad():
        for ids, cibles, _ in validation:
            s, p = perte_somme(ids, cibles, 1.0)  # non pondérée : comparable entre essais
            somme += s.item()
            n += p
    moteur.train()
    return somme / n


# --- mesure du taux de réponses et de la manière maison ----------------------
def generer(demande):
    texte = tokeniseur.apply_chat_template(
        messages(demande), tokenize=False, add_generation_prompt=True)
    ids = tokeniseur(texte, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
    with torch.no_grad():
        sortie = moteur.generate(
            input_ids=ids, max_new_tokens=MAX_NOUVEAUX, do_sample=False,
            eos_token_id=ID_FIN,
            pad_token_id=tokeniseur.pad_token_id if tokeniseur.pad_token_id is not None else ID_FIN,
            use_cache=True)
    nouveaux = sortie[0, ids.shape[1]:].tolist()
    reponse = tokeniseur.decode(nouveaux, skip_special_tokens=False)
    if not nouveaux or nouveaux[-1] != ID_FIN:
        return False, "length (n'a pas écrit <|im_end|>)", reponse
    if "<|im_start|>" in reponse:
        return False, "ouvre un nouveau tour", reponse
    return True, "stop", reponse.replace("<|im_end|>", "")


def mesure(etiquette):
    if not os.path.exists(EVAL):
        print(f"{EVAL} introuvable : mesure ignorée")
        return
    demandes = [d["demande"] for d in json.load(open(EVAL, encoding="utf-8"))]
    moteur.eval()
    fermees = maison = 0
    for demande in demandes:
        ferme, cause, reponse = generer(demande)
        fermees += ferme
        maison += ferme and est_maison(reponse)
        if not ferme:
            print(f"  ÉCHEC [{cause}] {demande[:60]!r} -> {reponse[:150]!r}")
    moteur.train()
    n = len(demandes)
    print(f"[{etiquette}] taux de réponses {fermees}/{n} = {fermees / n:.2f}   "
          f"manière maison {maison}/{n} = {maison / n:.2f}")


mesure("avant affinage")  # l'adaptateur vaut 0 : c'est le moteur de départ
print(f"perte de validation avant affinage {perte_validation():.3f}")

# --- entraînement -----------------------------------------------------------
pas_total = math.ceil(len(entrainement) / ACCUMULATION) * EPOQUES
adam = torch.optim.AdamW(entraines, lr=LR)
planning = get_cosine_schedule_with_warmup(adam, int(0.05 * pas_total), pas_total)

meilleure_val, meilleur_etat = float("inf"), None
for epoque in range(EPOQUES):
    random.shuffle(entrainement)
    somme, n_tokens = 0.0, 0
    for debut in range(0, len(entrainement), ACCUMULATION):
        groupe = entrainement[debut:debut + ACCUMULATION]
        poids_groupe = sum(n + POIDS_FIN - 1 for _, _, n in groupe)
        for ids, cibles, n in groupe:
            s, _ = perte_somme(ids, cibles, POIDS_FIN)
            (s / poids_groupe).backward()
            somme += s.item()
            n_tokens += n + POIDS_FIN - 1
        torch.nn.utils.clip_grad_norm_(entraines, 1.0)
        adam.step()
        planning.step()
        adam.zero_grad()
    val = perte_validation()
    print(f"époque {epoque + 1}, perte entraînement (pondérée) {somme / n_tokens:.3f}, "
          f"perte validation {val:.3f}, perplexité {2 ** (val / math.log(2)):.2f}")
    if val < meilleure_val:
        meilleure_val = val
        meilleur_etat = [p.detach().cpu().clone() for p in entraines]

with torch.no_grad():
    for p, sauve in zip(entraines, meilleur_etat):
        p.copy_(sauve.to(p.device))
for p in entraines:
    p.data = p.data.to(torch.float16)
moteur.save_pretrained(SORTIE)
with open(os.path.join(SORTIE, "chat_template.jinja"), "w", encoding="utf-8") as f:
    f.write(tokeniseur.chat_template)
print("adaptateur enregistré dans le dossier", SORTIE)

mesure("après affinage")
print("au service : stop_token_ids =", [ID_FIN], ", skip_special_tokens = False,",
      "mesurer finish_reason == 'stop', --chat-template", os.path.join(SORTIE, "chat_template.jinja"))