# SmolVLA checkpoint 00109477

Fine-tuned for the ViperX peg-insertion task. This inference package contains the weights at step 109,477, their observation and action processors, and the tokenizer and backbone configuration. The packaged policy executes five actions from each predicted chunk.

The weights were fine-tuned from [LeRobot SmolVLA](https://huggingface.co/lerobot/smolvla_base/tree/d9f33c94a60fb382c90dea2164c96845bd955e28). The tokenizer and backbone configuration come from [Hugging Face SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad). See [Apache License 2.0](LICENSE).

`model.safetensors` is stored with Git LFS. The SHA-256 of the downloaded file is `3bcf96c1347d7e69efb9eb41260992a74d7815d8bcca377bb8cd8eda104aa962`.
