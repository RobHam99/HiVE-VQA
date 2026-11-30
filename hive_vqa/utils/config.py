import yaml


def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    # Convert to a DotDict or Bunch for easy access (e.g., config.data.metadata)
    class Map(dict):
        def __getattr__(self, name): return self[name]
    
    return Map({k: Map(v) if isinstance(v, dict) else v for k, v in config.items()})


def write_config(f, cfg, prefix=""):
    for key, value in cfg.items():
        full_key = f"{prefix}.{key}" if prefix else key

        if isinstance(value, dict):
            write_config(f, value, full_key)
        else:
            f.write(f"{full_key}: {value}\n")