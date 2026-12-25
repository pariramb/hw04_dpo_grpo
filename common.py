"""Промпт, загрузка модели и генерация: одинаковы для обучения и для predict.py."""
import json

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MAX_NEW_TOKENS = 256
PROMPT = ("Solve the problem. Write a brief solution: 2-6 short lines with calculations, no headings or extra comments. "
          "End with the line \"#### <number>\".\n\nProblem: {question}")

# имена линейных слоёв: Gated DeltaNet, обычное внимание, MLP
LORA_TARGETS = ["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    return tok


def load_model():
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(get_device())


def lora_config(rank=16):
    return LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=LORA_TARGETS,
                      task_type="CAUSAL_LM")


def make_prompt(tok, question):
    messages = [{"role": "user", "content": PROMPT.format(question=question)}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.inference_mode()
def generate(model, tok, prompts, batch_size, **sampling):
    """Ответы на готовые промпты и их длины в токенах. Без sampling генерация жадная."""
    model.eval()
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    mode = {"do_sample": True, **sampling} if sampling else \
        {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    order = sorted(range(len(prompts)), key=lambda i: len(tok(prompts[i])["input_ids"]))
    texts, lengths = [None] * len(prompts), [0] * len(prompts)
    for k in range(0, len(order), batch_size):
        idx = order[k:k + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        ids, mask = enc["input_ids"].to(model.device), enc["attention_mask"].to(model.device)
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS,
                             eos_token_id=eos, pad_token_id=tok.pad_token_id, **mode)
        for i, seq in zip(idx, out[:, ids.shape[1]:].tolist()):
            if eos in seq:
                seq = seq[:seq.index(eos) + 1]
            lengths[i] = len(seq)
            texts[i] = tok.decode(seq, skip_special_tokens=True)
        print(f"  {min(k + batch_size, len(order))}/{len(order)}", flush=True)
    return texts, lengths
