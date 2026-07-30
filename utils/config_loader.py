from pathlib import Path
import yaml


class ConfigLoader:

    _config = None

    @classmethod
    def load_config(cls, config_path: str = "config/config.yaml"):

        if cls._config is not None:
            return cls._config

        config_file = Path(config_path)

        if not config_file.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {config_path}"
            )

        try:

            with open(config_file, "r", encoding="utf-8") as file:

                cls._config = yaml.safe_load(file)

        except yaml.YAMLError as e:

            raise Exception(
                f"Invalid YAML configuration: {e}"
            )

        return cls._config


def load_config():

    return ConfigLoader.load_config()