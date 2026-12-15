# Exporting and quantizing the model

1. Merge the final adapter into the base model (bf16):

   ```
   python scripts/export_model.py --base Qwen/Qwen2.5-1.5B-Instruct --adapter runs/grpo/adapter --out models/finreason-merged
   ```

2. Get llama.cpp (a release build, or clone and `pip install -r requirements.txt` for the converter):

   ```
   git clone https://github.com/ggml-org/llama.cpp
   python llama.cpp/convert_hf_to_gguf.py models/finreason-merged --outtype f16 --outfile models/finreason-f16.gguf
   llama-quantize models/finreason-f16.gguf models/finreason-q8_0.gguf Q8_0
   llama-quantize models/finreason-f16.gguf models/finreason-q4_k_m.gguf Q4_K_M
   ```

3. Score each variant on the test split (once), then build the table:

   ```
   pip install llama-cpp-python
   python scripts/run_eval.py --system grpo --split test --yes --name q8-cpu --gguf models/finreason-q8_0.gguf
   python scripts/run_eval.py --system grpo --split test --yes --name q4-cpu --gguf models/finreason-q4_k_m.gguf
   python scripts/run_eval.py --system grpo --split test --yes --name bf16-gpu --model models/finreason-merged --batch-size 1
   python scripts/bench.py --variant bf16-gpu=models/finreason-merged --variant q8-cpu=models/finreason-q8_0.gguf --variant q4-cpu=models/finreason-q4_k_m.gguf
   ```

Fill in `configs/prices.yaml` (with sources and date) before the last command.
