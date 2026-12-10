"""Check that the Modal secret `huggingface` grants access to the gated Llama models (prints only OK / NO ACCESS; the
token is never printed). CPU only, ~1 min.

    MODAL_PROFILE=YOUR_MODAL_PROFILE_B modal run scripts/modal_hf_check.py
"""
import modal

app = modal.App("amtr-hf-check")
image = modal.Image.debian_slim(python_version="3.13").pip_install("huggingface_hub")


@app.function(image=image, secrets=[modal.Secret.from_name("huggingface")], cpu=1, timeout=300)
def check() -> dict:
    import os
    from huggingface_hub import hf_hub_download
    tok = os.environ.get("HF_TOKEN")
    out = {"HF_TOKEN set": bool(tok)}
    for repo in ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.2-1B"):
        try:
            hf_hub_download(repo, "config.json", token=tok)
            out[repo] = "ACCESS OK"
        except Exception as e:  # noqa: BLE001
            out[repo] = f"NO ACCESS ({type(e).__name__})"
    return out


@app.local_entrypoint()
def main():
    print(check.remote(), flush=True)
