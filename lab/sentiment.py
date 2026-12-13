from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool

MODEL_ID = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
FILES = ("config.json", "model.safetensors", "special_tokens_map.json", "tokenizer_config.json", "vocab.txt")


class SentimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: Annotated[str, Field(min_length=8, max_length=2500)]
    download: StrictBool = False


class SentimentUnavailable(Exception):
    pass


def classify_text(config: SentimentConfig, cache: Path):
    import torch
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    try:
        snapshot = snapshot_download(
            MODEL_ID, revision=REVISION, allow_patterns=list(FILES), cache_dir=cache,
            token=False, local_files_only=not config.download, max_workers=1,
        )
        if not all((Path(snapshot) / name).is_file() for name in FILES):
            raise LocalEntryNotFoundError("Incomplete FinBERT snapshot")
    except LocalEntryNotFoundError as error:
        raise SentimentUnavailable("Локальная копия FinBERT отсутствует или загружена не полностью.") from error
    except (OSError, RuntimeError, HfHubHTTPError) as error:
        raise SentimentUnavailable("Загрузка FinBERT не удалась. Проверьте доступ к Hugging Face и повторите.") from error

    torch.set_num_threads(2)
    options = {"local_files_only": True, "trust_remote_code": False}
    try:
        tokenizer = AutoTokenizer.from_pretrained(snapshot, **options)
        model = AutoModelForSequenceClassification.from_pretrained(snapshot, use_safetensors=True, **options)
        model.eval()
        inputs = tokenizer(config.text, return_tensors="pt", truncation=True, max_length=192)
        with torch.inference_mode():
            scores = torch.softmax(model(**inputs).logits[0], dim=0).tolist()
    except (RuntimeError, ValueError, OSError, MemoryError) as error:
        raise SentimentUnavailable("FinBERT не удалось загрузить или выполнить на CPU.") from error
    return {
        "source": MODEL_ID, "revision": REVISION, "device": "cpu",
        "scores": [{"label": model.config.id2label[i], "score": value} for i, value in enumerate(scores)],
    }
