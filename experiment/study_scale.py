"""Run the same frozen design with the Qwen3 32B checkpoint."""
import study


if __name__ == "__main__":
    study.MODELS["qwen32"] = "qwen3:32b"
    study.main()
