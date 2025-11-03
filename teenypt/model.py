import os, json, requests
from dataclasses import dataclass
from pathlib import Path
from tinygrad.nn.state import torch_load
from tinygrad import Tensor
from tqdm import tqdm
from encoder import get_encoder

@dataclass
class ModelArtifacts:
  encoder: object
  hparams: dict
  weights: dict[str, Tensor]

class Model:
  def __init__(self):
    self.model_url = "https://huggingface.co/openai-community"
    self.model_repo = {"124M": "gpt2", "355M": "gpt2-medium", "774M": "gpt2-large", "1558M": "gpt2-xl"}
    self.download_chunk_size = 1024

  def download_model_files(self, model_size:int, mdir:Path):
    mdir.mkdir(parents=True)
    repo = self.model_repo[model_size]
    model_files = {
      "pytorch_model.bin": "pytorch_model.bin",
      "config.json": "config.json",
      "vocab.json": "encoder.json",
      "merges.txt": "vocab.bpe",
    }
    for f, s in model_files.items():
      with requests.get(f"{self.model_url}/{repo}/resolve/main/{f}", stream=True) as r:
        r.raise_for_status()
        n = int(r.headers.get("Content-Length", "0")) or None
        bar = tqdm(total=n, unit="B", unit_scale=True, desc=f, unit_divisor=self.download_chunk_size)
        with open(os.path.join(mdir, s), "wb") as f:
          for ch in r.iter_content(self.download_chunk_size):
            f.write(ch)
            bar.update(len(ch))
        bar.close()

  def load_parameters(self, model_dir:str, model_size:str) -> ModelArtifacts:
    if model_size not in self.model_repo: raise ValueError(f"invalid model size: {model_size}")
    base = Path(model_dir)
    mdir = base/model_size
    if not mdir.exists(): self.download_model_files(model_size, mdir)
    enc = get_encoder(model_size, base)
    cfg = json.load(open(mdir/"config.json"))
    hparams = {
      "n_vocab": cfg["vocab_size"], "n_ctx": cfg.get("n_positions", cfg.get("n_ctx")),
      "n_embd":  cfg["n_embd"], "n_head":  cfg["n_head"], "n_layer": cfg["n_layer"],
    }
    weights = torch_load(mdir/"pytorch_model.bin")
    return ModelArtifacts(enc, hparams, weights)