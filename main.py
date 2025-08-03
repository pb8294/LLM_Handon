from data.data import create_dataloader_v1
import torch
import tiktoken
from training.train import train_model
from utils.plotter import plot_losses
from utils.utils import generate_text_simple, text_to_token_ids, token_ids_to_text
from models.GPTmodel import GPTModel
from config.config import GPT_CONFIG_124M 

# Set the seed to ensure reproducible results
torch.manual_seed(123)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Instantiate GPT model wit the config
model = GPTModel(GPT_CONFIG_124M)
model = model.to(device)

# Get the number of parameters for simple display
total_params = sum(p.numel() for p in model.parameters())
total_params_gpt2 = (total_params - sum(p.numel() for p in model.output.parameters()))
print(f"Total Parameters: {total_params}, GPT parameters: {total_params_gpt2}")

# Load the data from the file
with open("the-verdict.txt", "r", encoding="utf-8") as file:
    text_data = file.read()
    
# Split the data into training and testing 
train_ratio = 0.90
split_idx = int(train_ratio * len(text_data))
training_data = text_data[:split_idx]
validate_data = text_data[split_idx:]
train_loader = create_dataloader_v1(
    training_data, 
    batch_size = 2,
    max_length = GPT_CONFIG_124M["context_length"],
    stride = GPT_CONFIG_124M["context_length"],
    drop_last = True,
    shuffle = True,
    num_workers = 0
)

valid_dataloader = create_dataloader_v1(
    validate_data, 
    batch_size = 2,
    max_length = GPT_CONFIG_124M["context_length"],
    stride = GPT_CONFIG_124M["context_length"],
    drop_last = False,
    shuffle = False,
    num_workers = 0
)

tokenizer = tiktoken.get_encoding('gpt2')
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.1)
num_epochs = 100
train_loss, val_loss, tokens_seen = train_model(model, train_loader, valid_dataloader, optimizer, device, num_epochs, eval_freq=5, eval_iter=5, start_context="Every move you make", tokenizer=tokenizer)

# Visualize the loss
x = torch.linspace(0, num_epochs, len(train_loss))
plot_losses(x, tokens_seen, train_loss, val_loss)