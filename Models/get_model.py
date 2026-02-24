from huggingface_hub import hf_hub_download
import shutil
import os

repo_id = "TheBloke/Mistral-7B-Instruct-v0.1-GGUF"
filename = "mistral-7b-instruct-v0.1.Q4_K_M.gguf"

print(f"⬇️ Downloading {filename} (approx 4.37 GB)...")

model_path = hf_hub_download(
    repo_id=repo_id, 
    filename=filename, 
    local_dir="."
)

print("✅ Download Complete!")

destination = "../k12_project/models/mistral-7b-instruct-v0.1.Q4_K_M.gguf"
print(f" Moving file to {destination}...")

os.makedirs(os.path.dirname(destination), exist_ok=True)
shutil.move(model_path, destination)

print(" Done!")