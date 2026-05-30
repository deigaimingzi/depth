from peft import LoraConfig, get_peft_model


def add_lora(model, cfg: dict):
    lora_cfg = LoraConfig(
        r=int(cfg["r"]),
        lora_alpha=int(cfg["alpha"]),
        lora_dropout=float(cfg["dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(cfg["target_modules"]),
    )
    return get_peft_model(model, lora_cfg)


def freeze_base_except_qgeo_and_lora(model) -> None:
    for _, param in model.named_parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        if "lora_" in name or "qgeo_adapter" in name:
            param.requires_grad = True
