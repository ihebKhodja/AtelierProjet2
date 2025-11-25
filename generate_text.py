import torch
from articleGeneration import RNN, evaluate, all_characters
import unidecode



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.serialization.add_safe_globals([RNN])
# --- Settings must match the model ---
hidden_size = 256
num_layers = 2

# Path to your trained model
model_path = "models/LSTM_256_2_2_256.pt"

# Load the model
decoder = torch.load(model_path, map_location=device, weights_only=False)
decoder.to(device)
decoder.eval()

# Generate text
seed = "The "
generated = evaluate(decoder=decoder, prime_str=seed, predict_len=1000, temperature=0.8)

print(generated)
