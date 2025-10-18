import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math
import random
import time
import os
import numpy as np

# --------------------------
# Config / hyperparams
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab_size = 2  # binary tokens {0,1}
d_model = 256
nhead = 8
num_layers = 8  
dim_feedforward = 512
dropout = 0.0
seq_len = 16     # length of prior sequence used as input (you can change)
batch_size = 32
epochs = 50
lr = 1e-4
seed = 42
random.seed(seed)
torch.manual_seed(seed)
np.random.seed(seed)

# --------------------------
# Flattening the latent codes
# --------------------------
# Load your binary latent codes
binary_codes = torch.load("binary_latent_codes_1.pt")  # shape [N, C, H, W]

# Flatten each latent tensor into a 1D vector
flat_codes = binary_codes.view(binary_codes.size(0), -1)  # shape [N, C*H*W]

print("Original shape:", binary_codes.shape)
print("Flattened shape:", flat_codes.shape)

# Optional: convert to int if you want 0/1 integers
flat_codes = flat_codes.round().int()
flat_codes = flat_codes[:100]  # first 100 images
flat_codes_1 = flat_codes[:512]  # first 512 images

# Save flattened codes
torch.save(flat_codes, "binary_latent_codes_flat.pt")
print("Saved flattened binary codes to binary_latent_codes_flat.pt")
torch.save(flat_codes_1, "binary_latent_codes_flat_1.pt")
print("Saved flattened binary codes to binary_latent_codes_flat_1.pt")

# --------------------------
# Utilities: Positional Encoding
# --------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # shape (1, max_len, d_model)

    def forward(self, x):
        # x: (B, L, D)
        L = x.size(1)
        return x + self.pe[:, :L, :]

# --------------------------
# Dataset: sliding windows from flat binary latents
# --------------------------
class LatentSequenceDataset(Dataset):
    def __init__(self, flat_codes_tensor, seq_len, mode="next_token"):
        # flat_codes_tensor: (N_images, latent_dim) with values 0/1 (float or int)
        # We'll create many sequences by sliding across images (option A) or within a long sequence (option B).
        # For simplicity we treat images as independent tokens streams and slice each flattened vector into sequences.
        if flat_codes_tensor.ndim != 2:
            raise ValueError("flat_codes_tensor must be 2D (N, latent_dim)")
        self.raw = flat_codes_tensor.long()  # ints 0/1
        self.seq_len = seq_len
        self.mode = mode

        # Build a big 1D stream by concatenating all flat codes (optionally shuffle order)
        # This yields many sliding windows for training autoregression.
        stream = self.raw.view(-1).clone()  # shape (N * latent_dim,)
        self.stream = stream
        self.total_len = self.stream.numel()

        # Number of sequences possible
        if mode == "histogram":
            # For histogram we need input seq_len tokens and one target token (next)
            self.num_samples = max(0, self.total_len - seq_len)
        else:
            # For next-token and seq2seq style (where we want pairs), create sliding windows of length seq_len+1
            # so that input = first seq_len, target = next seq_len (shifted by 1) or similar
            self.num_samples = max(0, self.total_len - (seq_len + 1) + 1)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # idx indexes into the big stream
        if self.mode == "histogram":
            # input: tokens [idx: idx+seq_len)
            # target: single token at position idx+seq_len
            start = idx
            inp = self.stream[start:start + self.seq_len]
            tgt = self.stream[start + self.seq_len]  # scalar
            return inp.long(), tgt.long()
        elif self.mode == "next_token":
            # We will return input = tokens [idx: idx+seq_len]
            # target = tokens [idx+1: idx+seq_len+1] (predict next token at each step)
            start = idx
            inp = self.stream[start:start + self.seq_len]
            tgt = self.stream[start + 1:start + 1 + self.seq_len]
            return inp.long(), tgt.long()
        elif self.mode == "seq2seq":
            # For seq2seq we can treat target length = seq_len as well,
            # make source = tokens [idx: idx+seq_len] and target = tokens [idx+seq_len: idx+2*seq_len]
            start = idx
            src = self.stream[start:start + self.seq_len]
            tgt = self.stream[start + self.seq_len:start + 2*self.seq_len]
            # If not enough tokens for full target, pad with zeros
            if tgt.size(0) < self.seq_len:
                pad = torch.zeros(self.seq_len - tgt.size(0), dtype=torch.long)
                tgt = torch.cat([tgt, pad], dim=0)
            return src.long(), tgt.long()
        else:
            raise ValueError("Unknown mode")

# --------------------------
# Model definitions
# --------------------------
class TransformerNextToken(nn.Module):
    """Input: (B, L) tokens. Output: (B, L, vocab) logits predicting next token at each position."""
    def __init__(self, vocab_size, d_model, nhead, num_layers, dim_feedforward, dropout=0.0, max_len=1024):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, x, src_mask=None):
        # x: (B, L) int tokens
        emb = self.token_embed(x)           # (B, L, D)
        emb = self.pos_enc(emb)             # (B, L, D)
        emb_t = emb.transpose(0,1)          # Transformer expects (L, B, D)
        # src_mask: (L, L) with True or float(-inf) in transformer; we'll pass additive mask as float
        out_t = self.transformer(emb_t, src_key_padding_mask=None, mask=src_mask)  # (L, B, D)
        out = out_t.transpose(0,1)         # (B, L, D)
        logits = self.out(out)             # (B, L, vocab)
        return logits

class TransformerSeq2Seq(nn.Module):
    """Standard encoder-decoder Transformer for seq2seq (both token sequences)."""
    def __init__(self, vocab_size, d_model, nhead, num_layers, dim_feedforward, dropout=0.1, max_len=1024):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # src: (B, Ls), tgt: (B, Lt)
        src_emb = self.pos_enc(self.token_embed(src))    # (B, Ls, D)
        tgt_emb = self.pos_enc(self.token_embed(tgt))    # (B, Lt, D)
        src_t = src_emb.transpose(0,1)  # (Ls, B, D)
        tgt_t = tgt_emb.transpose(0,1)  # (Lt, B, D)
        memory = self.encoder(src_t)    # (Ls, B, D)
        out_t = self.decoder(tgt_t, memory, tgt_mask=tgt_mask, memory_key_padding_mask=None)
        out = out_t.transpose(0,1)      # (B, Lt, D)
        logits = self.out(out)          # (B, Lt, vocab)
        return logits

class TransformerHistogram(nn.Module):
    """Inputs prior sequence, outputs a histogram (probabilities) over next token (vocab_size)."""
    def __init__(self, vocab_size, d_model, nhead, num_layers, dim_feedforward, dropout=0.1, max_len=1024):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # pooling + logits
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, vocab_size)
        )

    def forward(self, x, src_mask=None):
        # x: (B, L)
        emb = self.token_embed(x)           # (B, L, D)
        emb = self.pos_enc(emb)             # (B, L, D)
        emb_t = emb.transpose(0,1)          # (L, B, D)
        out_t = self.transformer(emb_t)     # (L, B, D)
        out = out_t.transpose(0,1)          # (B, L, D)
        # pool across L (use mean pooling)
        pooled = out.mean(dim=1)            # (B, D)
        logits = self.fc(pooled)            # (B, vocab)
        return logits                        # logits -> softmax for histogram

# --------------------------
# Mask helpers
# --------------------------
def generate_square_subsequent_mask(sz):
    # returns mask suitable for nn.Transformer with shape (sz, sz)
  # PyTorch uses float mask where True positions are masked via -inf additive mask for attention
    mask = torch.triu(torch.full((sz, sz), float('-inf')), diagonal=1)
    return mask.to(device)

# --------------------------
# Training loops for all three tasks
# --------------------------
def train_next_token(model, dataloader, epochs=10):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)
    model.train()
    seqL = seq_len
    causal_mask = generate_square_subsequent_mask(seqL)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=50, gamma=0.5)
    for e in range(epochs):
        t0 = time.time()
        total_loss = 0.0
        for batch_idx, (inp, tgt) in enumerate(dataloader):
            # inp: (B, L) target: (B, L) where target is next-token for each position
            inp = inp.to(device)
            tgt = tgt.to(device)
            logits = model(inp, src_mask=causal_mask)  # (B, L, vocab)
            B, L, V = logits.shape
            logits_flat = logits.view(B*L, V)
            tgt_flat = tgt.view(B*L)  # long
            loss = F.cross_entropy(logits_flat, tgt_flat)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            accuracy = (logits_flat.argmax(dim=1) == tgt_flat).float().mean().item()
        scheduler.step()
        print(f"[NextToken] Epoch {e+1}/{epochs} loss={total_loss/len(dataloader):.4f} time={time.time()-t0:.1f}s accuracy={accuracy:.4f}")
        if accuracy > 0.995:
            print("Reached high training accuracy; stopping early.")
            break

def train_seq2seq(model, dataloader, epochs=10):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for e in range(epochs):
        t0 = time.time()
        total_loss = 0.0
        for batch_idx, (src, tgt) in enumerate(dataloader):
            src = src.to(device)   # (B, Ls)
            tgt = tgt.to(device)   # (B, Lt)
            # Prepare decoder input: shifted right with start token (use 0 as start token)
            # For simplicity, decoder input = [0, tgt[:-1]]
            dec_in = torch.zeros_like(tgt)
            dec_in[:,1:] = tgt[:,:-1]
            # create tgt_mask (causal) for decoder
            Lt = dec_in.size(1)
            tgt_mask = generate_square_subsequent_mask(Lt)
            logits = model(src, dec_in, src_mask=None, tgt_mask=tgt_mask)  # (B, Lt, vocab)
            B, Lt, V = logits.shape
            logits_flat = logits.view(B*Lt, V)
            tgt_flat = tgt.view(B*Lt)
            loss = F.cross_entropy(logits_flat, tgt_flat, label_smoothing=0.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            preds = logits_flat.argmax(dim=1)
            acc = (preds == tgt_flat).float().mean().item()
        print(f"[Seq2Seq] Epoch {e+1}/{epochs} loss={total_loss/len(dataloader):.4f} time={time.time()-t0:.1f}s acc={acc:.4f}")

def train_histogram(model, dataloader, epochs=10):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for e in range(epochs):
        t0 = time.time()
        total_loss = 0.0
        for batch_idx, (inp, tgt) in enumerate(dataloader):
            inp = inp.to(device)   # (B, L)
            tgt = tgt.to(device)   # (B,) single token
            logits = model(inp)    # (B, vocab)
            loss = F.cross_entropy(logits, tgt)  # target is scalar class index (0 or 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"[Histogram] Epoch {e+1}/{epochs} loss={total_loss/len(dataloader):.4f} time={time.time()-t0:.1f}s")

# --------------------------
# Sampling utilities
# --------------------------
@torch.no_grad()
def sample_next_token(model, primer_seq, steps=1, temperature=0.1):
    # primer_seq: torch.LongTensor shape (L,) on device
    model.eval()
    seq = primer_seq.clone().to(device)
    for _ in range(steps):
        # take last seq_len tokens (or pad)
        if seq.size(0) >= seq_len:
            cur = seq[-seq_len:].unsqueeze(0)  # (1, L)
        else:
            pad = torch.zeros(seq_len - seq.size(0), dtype=torch.long, device=device)
            cur = torch.cat([pad, seq]).unsqueeze(0)
        logits = model(cur, src_mask=generate_square_subsequent_mask(seq_len))  # (1, L, V)
        # choose the prediction for the last position
        last_logits = logits[0, -1, :] / temperature
        probs = F.softmax(last_logits, dim=-1)
        tok = torch.multinomial(probs, num_samples=1)
        seq = torch.cat([seq, tok.view(1).to(seq.device)], dim=0)
    return seq.cpu()  # returns a cpu tensor of length primer_len + steps

@torch.no_grad()
def sample_seq2seq(model, src_seq, steps=None, temperature=0.1):
    # For seq2seq we assume we want to produce a target of length = seq_len (default)
    model.eval()
    src = src_seq.unsqueeze(0).to(device)  # (1, Ls)
    target_len = seq_len if steps is None else steps
    dec_in = torch.zeros((1, target_len), dtype=torch.long, device=device)
    # greedy / autoregressive decoding for decoder:
    for t in range(target_len):
        # prepare decoder input (dec_in has already generated tokens up to t-1)
        tgt_mask = generate_square_subsequent_mask(dec_in.size(1))
        logits = model(src, dec_in, src_mask=None, tgt_mask=tgt_mask)  # (1, Lt, V)
        # take token at position t (last generated) distribution
        out_logits = logits[0, t, :] / temperature
        probs = F.softmax(out_logits, dim=-1)
        tok = torch.argmax(probs)  # greedy
        dec_in[0, t] = tok
    return dec_in.squeeze(0).cpu()

@torch.no_grad()
def sample_histogram(model, primer_seq, temperature=1.0):
    model.eval()
    primer = primer_seq.clone().unsqueeze(0).to(device)
    logits = model(primer)  # (1, vocab)
    return F.softmax(logits / temperature, dim=-1).squeeze(0).cpu().numpy()

# --------------------------
# Memorization evaluation helpers
# --------------------------
def stream_contains_subsequence(stream_tensor, subseq_tensor, min_match_ratio=1.0):
    s = stream_tensor.numpy()
    sub = subseq_tensor.numpy()
    Ls = len(s); Lsub = len(sub)
    if Lsub > Ls:
        return False
    for i in range(Ls - Lsub + 1):
        match_len = np.sum(s[i:i+Lsub] == sub)
        if match_len / Lsub >= min_match_ratio:
            return True
    return False


def evaluate_memorization_next_token(model, ds_next, primer_positions, steps=16, temperature=0.7):
    stream = ds_next.stream.cpu()
    matches = 0
    tot = len(primer_positions)
    for pos in primer_positions:
        primer = stream[pos:pos+seq_len].long()  # primer sequence
        generated = sample_next_token(model, primer, steps=steps, temperature=temperature)  # CPU tensor
        # check if the entire generated sequence (primer + generated tail) appears as contiguous subsequence
        full = generated  # length seq_len + steps
        if stream_contains_subsequence(stream, full, min_match_ratio=0.8):
            matches += 1
    return matches / tot if tot>0 else 0.0

def evaluate_memorization_seq2seq(model, ds_seq2seq, primer_positions, temperature=0.1):
    # For seq2seq, primer is src at pos; we generate target_pred and check if src+target_pred exists in stream
    stream = ds_seq2seq.stream.cpu()
    matches = 0
    tot = len(primer_positions)
    for pos in primer_positions:
        src = stream[pos:pos+seq_len].long()
        gen_tgt = sample_seq2seq(model, src, steps=seq_len, temperature=temperature)
        full = torch.cat([src, gen_tgt], dim=0)
        if stream_contains_subsequence(stream, full, min_match_ratio=0.8):
            matches += 1
    return matches / tot if tot>0 else 0.0

def evaluate_memorization_histogram(model, ds_hist, primer_positions, draws=1, temperature=0.7):
    # For histogram we sample next token from predicted distribution and check if (primer + sampled_token) appears
    stream = ds_hist.stream.cpu()
    matches = 0
    tot = len(primer_positions)
    for pos in primer_positions:
        primer = stream[pos:pos+seq_len].long()
        probs = sample_histogram(model, primer, temperature=temperature)  # numpy array of size vocab
        # draw a token according to distribution
        tok = np.random.choice(np.arange(len(probs)), p=probs)
        full = torch.cat([primer, torch.tensor([tok], dtype=torch.long)], dim=0)
        if stream_contains_subsequence(stream, full, min_match_ratio=0.8):
            matches += 1
    return matches / tot if tot>0 else 0.0

# --------------------------
# Main entry: load latent codes, make datasets, train whichever model
# --------------------------
def main():
    # Load precomputed flat codes
    # Replace the path below with your actual file path.
    latent_path = "binary_latent_codes_flat.pt"
    latent_path_1 = "binary_latent_codes_flat_1.pt"
    if not os.path.exists(latent_path):
        raise FileNotFoundError(f"Please place your flat codes at {latent_path}")
    flat_codes = torch.load(latent_path)  # (N, latent_dim) ints 0/1 or floats
    if flat_codes.dtype != torch.long:
        flat_codes = flat_codes.long()

    print("Loaded flat codes:", flat_codes.shape)

    if not os.path.exists(latent_path_1):
        raise FileNotFoundError(f"Please place your flat codes at {latent_path_1}")
    flat_codes_1 = torch.load(latent_path_1)  # (N, latent_dim) ints 0/1 or floats
    if flat_codes_1.dtype != torch.long:
        flat_codes_1 = flat_codes_1.long()

    print("Loaded flat_1 codes:", flat_codes_1.shape)
    # Build datasets
    # 1) Next-token dataset (input seq_len -> target seq_len shifted)
    ds_next = LatentSequenceDataset(flat_codes, seq_len=seq_len, mode="next_token")
    loader_next = DataLoader(ds_next, batch_size=batch_size, shuffle=True, drop_last=True)

    # 2) Seq2Seq dataset
    '''ds_seq2seq = LatentSequenceDataset(flat_codes, seq_len=seq_len, mode="seq2seq")
    loader_seq2seq = DataLoader(ds_seq2seq, batch_size=batch_size, shuffle=False, drop_last=True)'''

    # 3) Histogram dataset
    ds_hist = LatentSequenceDataset(flat_codes_1, seq_len=seq_len, mode="histogram")
    loader_hist = DataLoader(ds_hist, batch_size=batch_size, shuffle=False, drop_last=True)

    # Create models
    model_next = TransformerNextToken(vocab_size=vocab_size, d_model=d_model, nhead=nhead, num_layers=num_layers, dim_feedforward=dim_feedforward, dropout=dropout, max_len=seq_len)
    #model_s2s = TransformerSeq2Seq(vocab_size=vocab_size, d_model=d_model, nhead=nhead, num_layers=num_layers, dim_feedforward=dim_feedforward, dropout=dropout, max_len=seq_len)
    model_hist = TransformerHistogram(vocab_size=vocab_size, d_model=d_model, nhead=nhead, num_layers=num_layers, dim_feedforward=dim_feedforward, dropout=dropout, max_len=seq_len)
   
    # Choose which to train. You can call each training function separately as desired.
    print("Starting training: Next-token prediction")
    train_next_token(model_next, loader_next, epochs=epochs)

    primer = ds_next.stream[:seq_len].long()
    generated = sample_next_token(model_next, primer, steps=seq_len, temperature=0.2)
    print("Generated:", generated.tolist())
    print("Matches training?", stream_contains_subsequence(ds_next.stream.cpu(), generated, min_match_ratio=0.8))

    # Prepare random primer positions for evaluation (use up to 100 primers)
    num_eval = 200
    # choose primer start indices uniformly within possible range
    possible = ds_next.total_len - seq_len - 1
    possible = max(possible, 1)
    primer_positions = np.random.randint(0, possible, size=min(num_eval, possible)).tolist()
    print("Evaluating memorization... (this may take a moment)")
    perc_next = evaluate_memorization_next_token(model_next, ds_next, primer_positions, steps=seq_len)
    print(f"Sequence→Token memorization: {perc_next*100:.2f}%")


    #print("Starting training: Sequence-to-sequence")
    #train_seq2seq(model_s2s, loader_seq2seq, epochs=epochs)

    print("Starting training: Histogram predictor")
    train_histogram(model_hist, loader_hist, epochs=epochs)

    # Save trained models
    torch.save(model_next.state_dict(), "model_next_token.pth")
    #torch.save(model_s2s.state_dict(), "model_seq2seq.pth")
    torch.save(model_hist.state_dict(), "model_histogram.pth")
    print("Saved model checkpoints.")

    # Prepare random primer positions for evaluation (use up to 100 primers)
    num_eval = 50
    # choose primer start indices uniformly within possible range
    possible = ds_next.total_len - seq_len - 1
    possible = max(possible, 1)
    primer_positions = np.random.randint(0, possible, size=min(num_eval, possible)).tolist()

    print("Evaluating memorization... (this may take a moment)")
    '''perc_next = evaluate_memorization_next_token(model_next, ds_next, primer_positions, steps=seq_len)
    print(f"Sequence→Token memorization: {perc_next*100:.2f}%")

    # Prepare random primer positions for evaluation (use up to 100 primers)
    num_eval = 50
    possible = ds_seq2seq.total_len - seq_len - 1
    possible = max(possible, 1)
    primer_positions = np.random.randint(0, possible, size=min(num_eval, possible)).tolist()

    perc_s2s = evaluate_memorization_seq2seq(model_s2s, ds_seq2seq, primer_positions)
    print(f"Sequence→Sequence memorization: {perc_s2s*100:.2f}%")'''

    perc_hist = evaluate_memorization_histogram(model_hist, ds_hist, primer_positions, draws=1)
    print(f"Sequence→Histogram memorization: {perc_hist*100:.2f}%")

    # Small sampling demo (use some random primer from stream)
    primer = ds_next.stream[:seq_len].long()  # take first seq_len tokens as primer
    sampled_seq = sample_next_token(model_next, primer, steps=10)
    print("Sampled seq (next-token model):", sampled_seq.tolist())

    hist = sample_histogram(model_hist, primer)
    print("Histogram (next token probs):", hist)  # length=vocab_size, sums ~1.0

if __name__ == "__main__":
    main()
