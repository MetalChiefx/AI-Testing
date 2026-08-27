import torch
import torch.nn as nn
from torch.nn import functional as F
from pathlib import Path
import json
import time
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

# --------------------------------------------------
# Configuration
# --------------------------------------------------

TRAINING_DIR = "training_data"
MODEL_DIR = "model"

MODEL_FILE = f"{MODEL_DIR}/pytorch_model.bin"
VOCAB_FILE = f"{MODEL_DIR}/vocab.json"
TOKENIZER_JSON = f"{MODEL_DIR}/tokenizer.json"
TOKENIZER_CONFIG = f"{MODEL_DIR}/tokenizer_config.json"
SPECIAL_TOKENS = f"{MODEL_DIR}/special_tokens_map.json"
CONFIG_FILE = f"{MODEL_DIR}/config.json"

BATCH_SIZE = 32
BLOCK_SIZE = 256          # Context window size
MAX_ITERS = 5000
EVAL_INTERVAL = 200
LEARNING_RATE = 3e-4
EVAL_ITERS = 100
EMBEDDING_DIM = 256
NUM_HEADS = 8
NUM_LAYERS = 6
DROPOUT = 0.2
GENERATE_TOKENS = 300

# --------------------------------------------------
# Device Setup
# --------------------------------------------------

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

device = get_device()
print(f"Using device: {device}")


# --------------------------------------------------
# Load Text
# --------------------------------------------------

def load_training_directory(directory):
    """
    Read all supported text files from a directory tree
    and combine them into a single training corpus.
    """

    training_path = Path(directory)

    if not training_path.exists():
        raise FileNotFoundError(
            f"Training directory not found: {directory}"
        )

    supported_extensions = {
        ".txt",
        ".md",
        ".log",
        ".csv",
        ".json"
    }

    combined_text = []
    file_count = 0

    for file_path in training_path.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            continue

        try:
            content = file_path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            combined_text.append(
                f"\n\n===== FILE: {file_path.name} =====\n\n"
            )

            combined_text.append(
                f"""
            
            ### DOCUMENT START ###
            FILE: {file_path.name}
            
            """
            )
            
            combined_text.append(content)
            
            combined_text.append(
                """
            
            ### DOCUMENT END ###
            
            """
            )

            file_count += 1

            print(f"Loaded: {file_path}")

        except Exception as e:
            print(f"Skipped {file_path}: {e}")

    full_text = "\n".join(combined_text)

    print(f"\nTotal files loaded: {file_count}")
    print(f"Total training characters: {len(full_text):,}")

    return full_text

text = load_training_directory(TRAINING_DIR)
print(
f"Training corpus size: "
f"{len(text):,} characters"
)

if len(text) < 100:
    print("Warning: Your text file is very small. The model may not learn useful patterns.")


# --------------------------------------------------
# Tokenizer
# --------------------------------------------------
TOKENIZER_DIR = "tokenizer"

def build_tokenizer():

    tokenizer_path = Path(TOKENIZER_DIR)

    if (tokenizer_path / "tokenizer.json").exists():

        return PreTrainedTokenizerFast.from_pretrained(
            TOKENIZER_DIR
        )

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=8000,
        special_tokens=[
            "[PAD]",
            "[UNK]",
            "[BOS]",
            "[EOS]"
        ]
    )

    tokenizer.train_from_iterator(
        [text],
        trainer=trainer
    )

    Path(TOKENIZER_DIR).mkdir(
    parents=True,
    exist_ok=True
    )
    tokenizer.save(f"{TOKENIZER_DIR}/tokenizer.json")

    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=f"{TOKENIZER_DIR}/tokenizer.json",
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]"
    )

    hf_tokenizer.save_pretrained(TOKENIZER_DIR)

    return hf_tokenizer
    
tokenizer = build_tokenizer()

vocab_size = tokenizer.vocab_size

print("Tokenizer vocabulary:", vocab_size)

print(f"Text length: {len(text)} characters")
print(f"Vocabulary size: {vocab_size}")

# --------------------------------------------------
# Prepare Dataset
# --------------------------------------------------

encoded_text = tokenizer.encode(text)

data = torch.tensor(
    encoded_text,
    dtype=torch.long
)

split_index = int(0.9 * len(data))
train_data = data[:split_index]
val_data = data[split_index:]


def get_batch(split):
    source_data = train_data if split == "train" else val_data

    if len(source_data) <= BLOCK_SIZE:
        raise ValueError(
            f"Text is too short for BLOCK_SIZE={BLOCK_SIZE}. "
            f"Add more text or reduce BLOCK_SIZE."
        )

    ix = torch.randint(len(source_data) - BLOCK_SIZE, (BATCH_SIZE,))

    x = torch.stack([source_data[i:i + BLOCK_SIZE] for i in ix])
    y = torch.stack([source_data[i + 1:i + BLOCK_SIZE + 1] for i in ix])

    x = x.to(device)
    y = y.to(device)

    return x, y

# --------------------------------------------------
# Transformer Components
# --------------------------------------------------

class AttentionHead(nn.Module):
    """
    One self-attention head.
    """

    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(EMBEDDING_DIM, head_size, bias=False)
        self.query = nn.Linear(EMBEDDING_DIM, head_size, bias=False)
        self.value = nn.Linear(EMBEDDING_DIM, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))
        )

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        batch_size, time_steps, channels = x.shape

        k = self.key(x)
        q = self.query(x)

        attention_scores = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)

        attention_scores = attention_scores.masked_fill(
            self.tril[:time_steps, :time_steps] == 0,
            float("-inf")
        )

        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        v = self.value(x)
        output = attention_weights @ v

        return output

class MultiHeadAttention(nn.Module):
    """
    Multiple self-attention heads in parallel.
    """

    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            AttentionHead(head_size) for _ in range(num_heads)
        ])

        self.projection = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        output = torch.cat([head(x) for head in self.heads], dim=-1)
        output = self.projection(output)
        output = self.dropout(output)
        return output


class FeedForward(nn.Module):
    """
    Simple feed-forward layer used inside each transformer block.
    """

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, 4 * EMBEDDING_DIM),
            nn.ReLU(),
            nn.Linear(4 * EMBEDDING_DIM, EMBEDDING_DIM),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.network(x)

class TransformerBlock(nn.Module):
    """
    Transformer block:
    - Multi-head self-attention
    - Feed-forward network
    - Residual connections
    - Layer normalization
    """

    def __init__(self):
        super().__init__()

        head_size = EMBEDDING_DIM // NUM_HEADS

        self.self_attention = MultiHeadAttention(NUM_HEADS, head_size)
        self.feed_forward = FeedForward()

        self.layer_norm_1 = nn.LayerNorm(EMBEDDING_DIM)
        self.layer_norm_2 = nn.LayerNorm(EMBEDDING_DIM)

    def forward(self, x):
        x = x + self.self_attention(self.layer_norm_1(x))
        x = x + self.feed_forward(self.layer_norm_2(x))
        return x

# --------------------------------------------------
# GPT-Style Language Model
# --------------------------------------------------

class TinyTransformerLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size, EMBEDDING_DIM)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, EMBEDDING_DIM)

        self.blocks = nn.Sequential(*[
            TransformerBlock() for _ in range(NUM_LAYERS)
        ])

        self.final_layer_norm = nn.LayerNorm(EMBEDDING_DIM)
        self.language_model_head = nn.Linear(EMBEDDING_DIM, vocab_size)

    def forward(self, index, targets=None):
        batch_size, time_steps = index.shape

        token_embeddings = self.token_embedding_table(index)

        position_indices = torch.arange(time_steps, device=device)
        position_embeddings = self.position_embedding_table(position_indices)

        x = token_embeddings + position_embeddings
        x = self.blocks(x)
        x = self.final_layer_norm(x)

        logits = self.language_model_head(x)

        if targets is None:
            loss = None
        else:
            batch_size, time_steps, channels = logits.shape

            logits = logits.view(batch_size * time_steps, channels)
            targets = targets.view(batch_size * time_steps)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, index, max_new_tokens):
        for _ in range(max_new_tokens):
            index_context = index[:, -BLOCK_SIZE:]

            logits, loss = self(index_context)

            logits = logits[:, -1, :]
            temperature = 0.8
            logits = logits / temperature
            top_k = 30
            values, indices = torch.topk(
                logits,
                top_k
            )
            
            filtered_logits = torch.full_like(
                logits,
                float("-inf")
            )
            
            filtered_logits.scatter_(
                1,
                indices,
                values
            )

            probabilities = F.softmax(
                logits,
                dim=-1
            )

            next_index = torch.multinomial(probabilities, num_samples=1)

            index = torch.cat((index, next_index), dim=1)

        return index

# --------------------------------------------------
# Loss Evaluation
# --------------------------------------------------

@torch.no_grad()
def estimate_loss(model):
    output = {}

    model.eval()

    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)

        for k in range(EVAL_ITERS):
            x_batch, y_batch = get_batch(split)
            logits, loss = model(x_batch, y_batch)
            losses[k] = loss.item()

        output[split] = losses.mean()

    model.train()

    return output

# --------------------------------------------------
# Save Model and Vocabulary
# --------------------------------------------------
def save_artifacts(model, tokenizer):

    Path(MODEL_DIR).mkdir(exist_ok=True)

    # Save model weights
    torch.save(model.state_dict(), MODEL_FILE)

    # -----------------------------
    # Vocabulary
    # -----------------------------
    vocab = tokenizer.get_vocab()

    with open(VOCAB_FILE, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)
    # -----------------------------
    # tokenizer.json
    # -----------------------------
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
       "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "[UNK]"
        }
    }

    with open(TOKENIZER_JSON, "w", encoding="utf-8") as f:
        json.dump(tokenizer_json, f, indent=2, ensure_ascii=False)

    # -----------------------------
    # tokenizer_config.json
    # -----------------------------
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": BLOCK_SIZE,
        "unk_token": "[UNK]",
        "bos_token": "[BOS]",
        "eos_token": "[EOS]",
        "pad_token": "[PAD]"
    }

    with open(TOKENIZER_CONFIG, "w") as f:
        json.dump(tokenizer_config, f, indent=2)

    # -----------------------------
    # special_tokens_map.json
    # -----------------------------
    special_tokens = {
        "unk_token": "[UNK]",
        "bos_token": "[BOS]",
        "eos_token": "[EOS]",
        "pad_token": "[PAD]"
    }

    with open(SPECIAL_TOKENS, "w") as f:
        json.dump(special_tokens, f, indent=2)

    # -----------------------------
    # config.json
    # -----------------------------
    config = {
        "model_type": "tiny_transformer",
        "vocab_size": vocab_size,
        "block_size": BLOCK_SIZE,
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT
    }

    with open(CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nSaved model package to {MODEL_DIR}/")

# --------------------------------------------------
# Main Training Loop
# --------------------------------------------------

def main():
    torch.manual_seed(1337)

    model = TinyTransformerLanguageModel().to(device)

    total_parameters = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_parameters:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    start_time = time.time()

    for iteration in range(MAX_ITERS):
        if iteration % EVAL_INTERVAL == 0 or iteration == MAX_ITERS - 1:
            losses = estimate_loss(model)
            elapsed = time.time() - start_time

            print(
                f"Step {iteration:5d} | "
                f"Train loss: {losses['train']:.4f} | "
                f"Val loss: {losses['val']:.4f} | "
                f"Elapsed: {elapsed:.1f}s"
            )

        x_batch, y_batch = get_batch("train")

        logits, loss = model(x_batch, y_batch)

        optimizer.zero_grad(set_to_none=True)

        loss.backward()
        optimizer.step()

    print("\nGenerating sample text...\n")

    start_token = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated_ids = model.generate(start_token, max_new_tokens=GENERATE_TOKENS)
    generated_text = tokenizer.decode(
        generated_ids[0].tolist(),
        skip_special_tokens=True
    )

    print(generated_text)

    save_artifacts(model, tokenizer)


if __name__ == "__main__":
    main()
    