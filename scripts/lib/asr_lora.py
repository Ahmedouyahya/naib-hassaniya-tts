"""Load a Hassaniya Whisper LoRA adapter on top of DesertMindAI/ASR-hassaniya-whisper-medium-v1.

Our adapters are private; any Whisper LoRA adapter directory (adapter_config.json + weights) works here.
Keys written by newer peft versions that the installed one does not know are dropped before loading.
"""
import inspect, json, tempfile, shutil
from pathlib import Path
from peft import LoraConfig, PeftModel


def load_adapter(model, adapter_dir):
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    known = set(inspect.signature(LoraConfig.__init__).parameters)
    dropped = sorted(k for k in cfg if k not in known and k not in ("peft_type", "auto_mapping", "base_model_name_or_path", "revision", "task_type"))
    if dropped:
        tmp = Path(tempfile.mkdtemp())
        for f in adapter_dir.iterdir():
            if f.is_file(): shutil.copy(f, tmp / f.name)
        (tmp / "adapter_config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k not in dropped}))
        adapter_dir = tmp
    return PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload(), dropped
