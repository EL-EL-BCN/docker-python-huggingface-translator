import os
from huggingface_hub import snapshot_download

MODELS = {
    'es': 'Helsinki-NLP/opus-mt-en-es',
    'ca': 'projecte-aina/aina-translator-en-ca',
    'fr': 'Helsinki-NLP/opus-mt-en-fr',
    'de': 'Helsinki-NLP/opus-mt-en-de',
    'it': 'Helsinki-NLP/opus-mt-en-it',
    'nl': 'Helsinki-NLP/opus-mt-en-nl',
    'da': 'Helsinki-NLP/opus-mt-en-da',
    'no': 'Confused404/eng-gmq-finetuned_v2-no',
    'sv': 'Helsinki-NLP/opus-mt-en-sv',
    'fi': 'Helsinki-NLP/opus-mt-en-fi',
}

BASE_DIR = "/models"


# ---------------------------------------------------------
# Correct validation rules per model family
# ---------------------------------------------------------
def model_is_valid(path: str, model_name: str) -> bool:
    if not os.path.isdir(path):
        return False

    files = set(os.listdir(path))

    # AINA CTranslate2 model
    if "projecte-aina" in model_name:
        return (
            "spm.model" in files and
            ("model.bin" in files or "model.pt" in files)
        )

    # Marian models
    if "Helsinki-NLP" in model_name:
        return (
            "pytorch_model.bin" in files or
            "model.bin" in files or
            "model.safetensors" in files
        )

    # Norwegian ByT5
    if "Confused404" in model_name:
        return (
            "pytorch_model.bin" in files or
            "model.bin" in files or
            "model.safetensors" in files
        )

    return False

# ---------------------------------------------------------
# Download logic
# ---------------------------------------------------------
def ensure_model(model_name: str, model_path: str):
    if model_is_valid(model_path, model_name):
        print(f"Model already present and valid: {model_name}")
        return

    print(f"Downloading model: {model_name}")
    os.makedirs(model_path, exist_ok=True)

    try:
        snapshot_download(
            repo_id=model_name,
            local_dir=model_path,
            local_dir_use_symlinks=False
        )
    except Exception as e:
        print(f"❌ ERROR downloading {model_name}: {e}")
        return

    if model_is_valid(model_path, model_name):
        print(f"✅ Downloaded successfully: {model_name}")
    else:
        print(f"❌ Download incomplete or invalid for {model_name}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():
    for lang, model_name in MODELS.items():
        model_path = os.path.join(BASE_DIR, lang)
        ensure_model(model_name, model_path)


if __name__ == "__main__":
    main()





