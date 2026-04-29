# ─────────────────────────────────────────────────────────────
# inference.py
# Must match EXACTLY the model architecture in 05_model.py
# ─────────────────────────────────────────────────────────────
import os
import re
import math
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

# FP16-safe mask value — must match 05_model.py
MASK_VAL = -1e4


# ─────────────────────────────────────────────
#  TEXT CLEANING  (same as 04_dataset.py)
# ─────────────────────────────────────────────

def clean_text(text):
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'\$.*?\$', '', text, flags=re.DOTALL)
    text = re.sub(r'\\[a-zA-Z]+\{.*?\}', '', text)
    text = re.sub(r'\\[a-zA-Z]+', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-z0-9\s\-]', ' ', text)
    text = re.sub(r'(\w)-(\w)', r'\1 \2', text)
    return re.sub(r'\s+', ' ', text).strip()


# ─────────────────────────────────────────────
#  VOCABULARY  (same structure as 04_dataset.py)
# ─────────────────────────────────────────────

class Vocabulary:
    PAD_TOKEN = '<PAD>'
    SOS_TOKEN = '<SOS>'
    EOS_TOKEN = '<EOS>'
    UNK_TOKEN = '<UNK>'

    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}

    def __len__(self):
        return len(self.word2idx)

    @staticmethod
    def load(path):
        import __main__
        # Ensure Vocabulary is available in __main__ for pickle
        if not hasattr(__main__, 'Vocabulary'):
            setattr(__main__, 'Vocabulary', Vocabulary)
        with open(path, 'rb') as f:
            return pickle.load(f)


# ─────────────────────────────────────────────
#  MODEL COMPONENTS
#  Must exactly match 05_model.py
# ─────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k     = d_model // n_heads
        self.n_heads = n_heads
        self.d_model = d_model
        self.W_q     = nn.Linear(d_model, d_model, bias=False)
        self.W_k     = nn.Linear(d_model, d_model, bias=False)
        self.W_v     = nn.Linear(d_model, d_model, bias=False)
        self.W_o     = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale   = math.sqrt(self.d_k)

    def split_heads(self, x):
        B, S, _ = x.shape
        return x.view(B, S, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, q, k, v, mask=None):
        Q = self.split_heads(self.W_q(q))
        K = self.split_heads(self.W_k(k))
        V = self.split_heads(self.W_v(v))
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        if mask is not None:
            scores = scores.masked_fill(~mask, MASK_VAL)
        scores = scores.clamp(min=-1e4, max=1e4)
        attn   = F.softmax(scores, dim=-1).clamp(min=1e-9)
        attn   = self.dropout(attn)
        context = torch.matmul(attn, V)
        B, H, T, _ = context.shape
        context  = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.W_o(context), attn.mean(dim=1)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff         = FeedForward(d_model, d_ff, dropout)
        self.norm1      = nn.LayerNorm(d_model)
        self.norm2      = nn.LayerNorm(d_model)
        self.norm3      = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask, tgt_mask):
        sa, _    = self.self_attn(x, x, x, tgt_mask)
        x        = self.norm1(x + self.dropout(sa))
        ca, attn = self.cross_attn(x, enc_out, enc_out, src_mask)
        x        = self.norm2(x + self.dropout(ca))
        x        = self.norm3(x + self.ff(x))
        return x, attn


class Decoder(nn.Module):
    def __init__(self, tgt_vocab_size, d_model,
                 n_heads, n_layers, d_ff, dropout):
        super().__init__()
        self.embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        self.pos_enc   = PositionalEncoding(d_model, 512, dropout)
        self.layers    = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm  = nn.LayerNorm(d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, tgt, enc_out, src_mask, tgt_mask):
        x    = self.embedding(tgt) * self.scale
        x    = self.pos_enc(x)
        attn = None
        for layer in self.layers:
            x, attn = layer(x, enc_out, src_mask, tgt_mask)
        return self.norm(x), attn


class CopyMechanism(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

    def forward(self, dec_out, enc_out, attn_weights):
        context = torch.bmm(attn_weights, enc_out)
        p_gen   = self.gate(
            torch.cat([dec_out, context, dec_out * context], dim=-1)
        )
        return p_gen, context


# ─────────────────────────────────────────────
#  MASK HELPERS
# ─────────────────────────────────────────────

def make_src_mask(attention_mask):
    return attention_mask.bool().unsqueeze(1).unsqueeze(2)

def make_tgt_mask(tgt, device):
    B, T  = tgt.shape
    pad_m = (tgt != 0).unsqueeze(1).unsqueeze(2)
    sub_m = torch.tril(
        torch.ones(T, T, dtype=torch.bool, device=device)
    )
    return pad_m & sub_m


# ─────────────────────────────────────────────
#  FULL MODEL  (must match 05_model.py exactly)
# ─────────────────────────────────────────────

class SciBERTWithCopyDecoder(nn.Module):
    def __init__(self, tgt_vocab_size,
                 d_model      = 256,
                 n_heads      = 8,
                 n_dec_layers = 4,
                 d_ff         = 512,
                 dropout      = 0.1,
                 scibert_path = 'C:/scibert/'):
        super().__init__()
        self.tgt_vocab_size = tgt_vocab_size
        self.scibert        = AutoModel.from_pretrained(scibert_path)
        scibert_dim         = self.scibert.config.hidden_size   # 768
        self.enc_proj       = nn.Linear(scibert_dim, d_model)
        self.enc_norm       = nn.LayerNorm(d_model)
        self.decoder        = Decoder(tgt_vocab_size, d_model,
                                      n_heads, n_dec_layers,
                                      d_ff, dropout)
        self.output_proj    = nn.Linear(d_model, tgt_vocab_size)
        self.copy_mech      = CopyMechanism(d_model)

    def _encode(self, input_ids, attention_mask):
        # Always run SciBERT in FP32 — matches training behaviour
        with torch.no_grad():
            out = self.scibert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        enc = out.last_hidden_state.float()
        enc = F.gelu(self.enc_proj(enc))
        enc = enc.clamp(min=-10.0, max=10.0)
        enc = self.enc_norm(enc)
        return enc

    @torch.no_grad()
    def generate(self, input_ids, attention_mask,
                 src_ext_ids, sos_idx, eos_idx,
                 tgt_vocab, oov_words,
                 max_oov=0, max_len=20, beam_width=5,
                 length_penalty=0.7, no_repeat_ngram=3):

        self.eval()
        device   = input_ids.device
        enc_out  = self._encode(input_ids, attention_mask)
        src_mask = make_src_mask(attention_mask)
        unk_idx  = tgt_vocab.word2idx.get('<UNK>', 3)
        Sw       = src_ext_ids.size(1)

        def get_banned(seq, n):
            if len(seq) < n:
                return set()
            ngram = tuple(seq[-(n - 1):])
            return {
                seq[i + n - 1]
                for i in range(len(seq) - n + 1)
                if tuple(seq[i: i + n - 1]) == ngram
            }

        beams, completed = [([sos_idx], 0.0)], []

        for _ in range(max_len):
            new_beams = []
            for seq, lp in beams:
                if seq[-1] == eos_idx:
                    pen = ((5 + len(seq)) / 6) ** length_penalty
                    completed.append((seq, lp / pen))
                    continue

                # Map OOV indices (>= tgt_vocab_size) to UNK for the decoder's embedding layer
                dec_input = [t if t < self.tgt_vocab_size else unk_idx for t in seq]
                tgt_t = torch.tensor(
                    [dec_input], dtype=torch.long, device=device
                )
                tgt_m = make_tgt_mask(tgt_t, device)

                dec_out, attn = self.decoder(
                    tgt_t, enc_out, src_mask, tgt_m
                )
                dl = dec_out[:, -1:].clamp(min=-10.0, max=10.0)
                al = attn[:, -1:]

                vd    = F.softmax(
                    self.output_proj(dl), dim=-1
                ).clamp(min=1e-9)
                pg, _ = self.copy_mech(dl, enc_out, al)
                pg    = pg.clamp(min=1e-4, max=1.0 - 1e-4)

                ext = self.tgt_vocab_size + max_oov
                gd  = pg * vd
                if max_oov > 0:
                    gd = torch.cat(
                        [gd, torch.zeros(1, 1, max_oov, device=device)],
                        dim=-1
                    )

                S_bert = al.size(2)
                aw = (al[:, :, :Sw]
                      if Sw <= S_bert
                      else F.pad(al, (0, Sw - S_bert), value=0.0))
                aw = aw / aw.sum(dim=-1, keepdim=True).clamp(min=1e-9)

                cd = torch.zeros(1, 1, ext, device=device)
                cd.scatter_add_(
                    2, src_ext_ids.unsqueeze(1), (1.0 - pg) * aw
                )

                final = (gd + cd).squeeze().clamp(min=1e-9)
                if final.dim() == 0:
                    final = final.unsqueeze(0)
                logp = torch.log(final)

                # Penalties
                if unk_idx < len(logp):
                    logp[unk_idx] -= 50.0
                for t in get_banned(seq, no_repeat_ngram):
                    if 0 <= t < len(logp):
                        logp[t] = MASK_VAL
                for t in set(seq[-6:]):
                    if 0 <= t < len(logp) and t not in (sos_idx, eos_idx):
                        logp[t] -= 3.0
                if len(seq) < 4 and eos_idx < len(logp):
                    logp[eos_idx] -= 15.0

                k = min(beam_width, logp.size(0))
                top_lp, top_idx = logp.topk(k)
                for tlp, tidx in zip(top_lp.tolist(), top_idx.tolist()):
                    new_beams.append((seq + [int(tidx)], lp + tlp))

            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_width]
            if not beams:
                break

        for seq, lp in beams:
            pen = ((5 + len(seq)) / 6) ** length_penalty
            completed.append((seq, lp / pen))

        completed.sort(key=lambda x: x[1], reverse=True)
        return completed[0][0] if completed else [sos_idx, eos_idx]


# ─────────────────────────────────────────────
#  LOAD MODEL
#  Uses CPU-first loading to avoid CUDA errors
# ─────────────────────────────────────────────

def load_model(model_path='models/best_model.pt',
               vocab_dir='models/',
               scibert_local_path='C:/scibert/',
               device=None):

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Reset GPU state before loading
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # Step 1: Load checkpoint to CPU always
    ckpt   = torch.load(model_path, map_location='cpu')
    config = ckpt['config']

    # Step 2: Load vocabulary
    tgt_vocab = Vocabulary.load(os.path.join(vocab_dir, 'tgt_vocab.pkl'))

    # Step 3: Resolve SciBERT path
    scibert_path = (
        scibert_local_path
        if os.path.exists(scibert_local_path)
        else config.get('scibert_path', 'allenai/scibert_scivocab_uncased')
    )
    tokenizer = AutoTokenizer.from_pretrained(scibert_path)

    # Step 4: Build model on CPU first
    model = SciBERTWithCopyDecoder(
        tgt_vocab_size = len(tgt_vocab),
        d_model        = config['d_model'],
        n_heads        = config['n_heads'],
        n_dec_layers   = config['n_dec_layers'],
        d_ff           = config['d_ff'],
        dropout        = config['dropout'],
        scibert_path   = scibert_path,
    )

    # Step 5: Load weights on CPU
    model.load_state_dict(ckpt['model_state_dict'])

    # Step 6: Move to GPU only after weights are loaded
    model = model.to(device)
    model.eval()

    print(f'  Model loaded   : {model_path}')
    print(f'  Epoch trained  : {ckpt["epoch"]}')
    print(f'  Best val loss  : {ckpt["val_loss"]:.4f}')
    print(f'  Running on     : {device}')
    return model, tgt_vocab, tokenizer, device


# ─────────────────────────────────────────────
#  DOMAIN DETECTION
# ─────────────────────────────────────────────

def detect_domain(abstract):
    nlp_kw = [
        'language model', 'machine translation', 'summarization',
        'named entity', 'sentiment', 'text classification',
        'question answering', 'tokenization', 'natural language',
        'nlp', 'word embedding', 'language generation', 'parsing',
        'neural machine', 'language understanding',
    ]
    ml_kw = [
        'neural network', 'deep learning', 'gradient descent',
        'classification', 'regression', 'reinforcement learning',
        'convolutional', 'optimization', 'batch normalization',
        'convergence', 'generative model', 'variational',
        'overfitting', 'loss function', 'learning rate',
    ]
    t   = abstract.lower()
    nlp = sum(1 for k in nlp_kw if k in t)
    ml  = sum(1 for k in ml_kw  if k in t)
    return 'NLP' if nlp >= ml else 'ML'


# ─────────────────────────────────────────────
#  DECODE WITH OOV RESOLUTION
# ─────────────────────────────────────────────

def decode_with_oov(indices, tgt_vocab, oov_words):
    words = []
    for idx in indices:
        idx = int(idx)
        if idx < len(tgt_vocab):
            word = tgt_vocab.idx2word.get(idx, tgt_vocab.UNK_TOKEN)
        else:
            pos  = idx - len(tgt_vocab)
            word = (oov_words[pos]
                    if pos < len(oov_words)
                    else tgt_vocab.UNK_TOKEN)
        if word in (tgt_vocab.EOS_TOKEN, tgt_vocab.PAD_TOKEN):
            break
        if word == tgt_vocab.SOS_TOKEN:
            continue
        words.append(word)
    return words


# ─────────────────────────────────────────────
#  POST-PROCESSING
# ─────────────────────────────────────────────

def post_process(words, domain):
    words = [w for w in words
             if w not in ('<UNK>', 'unk', '<pad>', '<sos>', '<eos>')]
    bad = {'[nlp]', '[ml]', '[nlp', 'ml]', 'nlp]', '[ml', 'nlp', 'ml'}
    words = [w for w in words if w.lower() not in bad]
    if not words:
        return f'[{domain}] Research Paper'

    deduped = [words[0]]
    for w in words[1:]:
        if w != deduped[-1]:
            deduped.append(w)

    if len(deduped) > 3:
        result = list(deduped[:2])
        for i in range(2, len(deduped)):
            if (deduped[i-1], deduped[i]) != (result[-2], result[-1]):
                result.append(deduped[i])
        deduped = result

    title = ' '.join(deduped)
    return f'[{domain}] {title[0].upper() + title[1:]}'


# ─────────────────────────────────────────────
#  GENERATE TITLE  (full pipeline)
# ─────────────────────────────────────────────

def generate_title(abstract, model, tgt_vocab,
                   tokenizer, device,
                   max_src_len=256, beam_width=5):
    model.eval()
    domain         = detect_domain(abstract)
    clean_abstract = clean_text(abstract)

    enc = tokenizer(
        f'[{domain}] {abstract}',
        max_length     = max_src_len,
        padding        = 'max_length',
        truncation     = True,
        return_tensors = 'pt'
    )
    input_ids = enc['input_ids'].to(device)
    attn_mask = enc['attention_mask'].to(device)

    tokens      = clean_abstract.split()[:max_src_len]
    oov_words, src_ext_ids = [], []
    for token in tokens:
        if token in tgt_vocab.word2idx:
            src_ext_ids.append(tgt_vocab.word2idx[token])
        else:
            if token not in oov_words:
                oov_words.append(token)
            src_ext_ids.append(
                len(tgt_vocab) + oov_words.index(token)
            )

    src_ext = torch.tensor(
        src_ext_ids, dtype=torch.long
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        ids = model.generate(
            input_ids      = input_ids,
            attention_mask = attn_mask,
            src_ext_ids    = src_ext,
            sos_idx        = tgt_vocab.word2idx['<SOS>'],
            eos_idx        = tgt_vocab.word2idx['<EOS>'],
            tgt_vocab      = tgt_vocab,
            oov_words      = oov_words,
            max_oov        = len(oov_words),
            max_len        = 20,
            beam_width     = beam_width,
            length_penalty = 0.7,
            no_repeat_ngram= 3,
        )

    words = decode_with_oov(ids, tgt_vocab, oov_words)
    return post_process(words, domain), domain