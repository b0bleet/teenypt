import typer
from functools import reduce
from typing_extensions import Annotated
from typing import Optional
from tinygrad import Tensor
from tinygrad.nn import Embedding, Linear
from tinygrad.nn.state import load_state_dict
from model import Model, ModelArtifacts

class FeedForward:
  def __init__(self, n_embd, hn_embd):
      self.c_fc = Linear(n_embd, hn_embd, bias=True)
      self.c_proj = Linear(hn_embd, n_embd, bias=True)

  def __call__(self, x:Tensor) -> Tensor: return self.c_proj(self.c_fc(x).gelu())

class Attention:
  def __init__(self, n_embd, n_head):
    self.c_attn = Linear(n_embd, n_embd * 3, bias=True)
    self.c_proj = Linear(n_embd, n_embd, bias=True)
    self.n_head = n_head
    self.n_embd = n_embd
    self.head_dim = n_embd // n_head

  def __call__(self, x:Tensor) -> Tensor:
    if x.ndim == 2: x = x.reshape(1, *x.shape)
    bsize, sqlen, _ = x.shape
    q, k, v = self.c_attn(x).chunk(3, dim=-1)
    q, k, v = (t.reshape(bsize, sqlen, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))
    mask = Tensor.full((1, 1, sqlen, sqlen), float("-inf")).triu(1) if sqlen > 1 else None
    out = q.scaled_dot_product_attention(k, v, mask).transpose(1, 2).reshape(bsize, sqlen, self.n_embd)
    return self.c_proj(out)

class LayerNorm:
  def __init__(self, n_embd):
    self.eps = 1e-5
    self.weight = Tensor.ones(n_embd)
    self.bias = Tensor.zeros(n_embd)

  def __call__(self, x:Tensor) -> Tensor: return x.layernorm(eps=self.eps) * self.weight + self.bias

class TransformerBlock:
  def __init__(self, n_embd, n_head):
    self.ln_1 = LayerNorm(n_embd)
    self.ln_2 = LayerNorm(n_embd)
    self.attn = Attention(n_embd, n_head)
    self.mlp = FeedForward(n_embd, 4 * n_embd)

  def __call__(self, x:Tensor) -> Tensor:
    h = x + self.attn(self.ln_1(x))
    return h + self.mlp(self.ln_2(h))

class Transformer:
  def __init__(self, n_vocab, n_ctx, n_embd, n_head, n_layer):
    self.wte, self.wpe = Embedding(n_vocab, n_embd), Embedding(n_ctx, n_embd)
    self.h = [TransformerBlock(n_embd, n_head) for _ in range(n_layer)]
    self.ln_f, self.lm_head = LayerNorm(n_embd), Linear(n_embd, n_vocab, bias=False)

  def __call__(self, tokens:Tensor) -> Tensor:
    if tokens.ndim == 1: tokens = tokens.reshape(1, -1)
    pos = Tensor.arange(0, tokens.shape[1]).reshape(1, -1)
    h = self.wte(tokens) + self.wpe(pos)
    h = reduce(lambda x, layer: layer(x), self.h, h)
    return self.lm_head(self.ln_f(h))

class GPT2:
  def __init__(self, model_art: ModelArtifacts):
    self.m = Transformer(**model_art.hparams)
    td = {"attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"}
    weights = {k:(v.T if any(k.endswith(t) for t in td) else v) for k,v in dict(model_art.weights).items()}
    weights["lm_head.weight"] = weights["wte.weight"]
    load_state_dict(self.m, weights)

  def run(self, inputs:list, n_tokens:int, temp:float|None):
    for _ in range(n_tokens):
      t = Tensor(inputs).reshape(1, -1)
      logits = self.m(t)[0, -1]
      if temp is not None and temp > 0.0:
        scaled_logits = logits / temp
        # sample from temperature-scaled distribution
        tok = scaled_logits.softmax().multinomial()
      else:
        tok = logits.argmax()
      inputs.append(tok.item())
    return inputs[-n_tokens:]

def main(
  prompt:Annotated[str, typer.Option(..., help="Prompt")],
  model_dir:Annotated[str, typer.Option(help="Models directory")]="models",
  model_size:Annotated[str, typer.Option(help="Model size")]="124M",
  n_tokens:Annotated[int, typer.Option(help="Tokens number")]=40,
  temperature:Annotated[Optional[float], typer.Option(..., help="Temperature")]=None,
):
  art = Model().load_parameters(model_dir, model_size)
  input_ids = art.encoder.encode(prompt)
  gpt2 = GPT2(art)
  output_ids = gpt2.run(input_ids, n_tokens, temperature)
  output_text = art.encoder.decode(output_ids)
  print(output_text)

if __name__ == "__main__":
  typer.run(main)